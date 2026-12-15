"""Session recorder shared by ``record.py`` (CLI) and ``webapp/`` (browser).

Streams, all stamped with ``time.monotonic()`` on this computer:

* MR60BHA2 radar over USB serial (thread)          -> radar_phase / radar_vitals
* Polar H10 ECG (PMD) + RR (HR service) over BLE    -> h10_ecg / h10_rr
* Polar Verity Sense PPI (PMD) over BLE             -> verity_ppi

Warm-up: everything is recorded, but the measurement window only starts once
every enabled stream has delivered data for ``warmup`` seconds (Polar signals
need ~50 s to settle). ``meta["analysis_start_host_t"]`` marks its end and
``analyze.py`` skips what came before.

Besides the CSV files, the recorder keeps short live buffers (ECG, radar
phase, heart rate per device) for the web dashboard; see ``snapshot()``.
"""
import asyncio
import csv
import datetime as dt
import json
import os
import threading
import time
from collections import deque

from . import protocol as P
from .session import (COLUMNS, H10_ECG, H10_RR, META, RADAR_PHASE,
                      RADAR_RAW, RADAR_VITALS, VERITY_PPI)

BAUD = 115200
PREFIX = {"h10": "Polar H10", "verity": "Polar Sense"}

# Longest silence tolerated on a running stream before reconnecting. The
# Verity Sense sends its first PPI ~16-20 s after start, then a batch every
# ~5 s; the H10 sends ECG frames several times per second.
STALL_S = {"h10": 10.0, "verity": 45.0}

# Radar port silent this long -> close and reopen it.
RADAR_SILENT_S = 10.0

# Distance frames but no phase frames this long -> report "no vitals".
NO_VITALS_S = 5.0

# If some enabled stream still has no data this long after the warm-up
# should have ended, the measurement starts anyway (with a warning).
WARMUP_GRACE_S = 120.0


class Sink:
    """Line-buffered CSV file with a row counter."""

    def __init__(self, folder, name):
        self.f = open(os.path.join(folder, name), "w", newline="", buffering=1)
        self.w = csv.writer(self.f)
        self.w.writerow(COLUMNS[name])
        self.rows = 0

    def write(self, row):
        self.w.writerow(row)
        self.rows += 1

    def close(self):
        self.f.close()


def find_ports():
    # radar-h10-study: cross-platform (macOS/Linux/Windows) via platform_io
    from platform_io import find_xiao_ports
    return find_xiao_ports()


async def find_polar(kind, ident, timeout=15.0):
    from bleak import BleakScanner

    if ident and ("-" in ident or ":" in ident):        # address / CoreBluetooth UUID
        return await BleakScanner.find_device_by_address(ident, timeout=timeout)

    def match(dev, adv):
        name = dev.name or adv.local_name or ""
        return name.startswith(PREFIX[kind]) and (not ident or ident.upper() in name.upper())

    return await BleakScanner.find_device_by_filter(match, timeout=timeout)


class Recorder:
    """One recording session. ``run()`` blocks; ``start()`` runs it in a
    background thread; ``stop()`` may be called from any thread."""

    def __init__(self, subject, duration=600.0, warmup=60.0, port=None, h10=None,
                 verity=None, out="sessions", posture="supine", distance_cm=None,
                 notes="", status_every=5.0, on_log=None):
        self.subject = subject
        self.duration = float(duration)
        self.warmup = float(warmup)
        self.port = port            # None = auto-detect, "none" = no radar
        self.h10 = h10              # None = first found, "none" = skip, else ID/address
        self.verity = verity
        self.out = out
        self.posture = posture
        self.distance_cm = distance_cm
        self.notes = notes
        self.status_every = status_every
        self.on_log = on_log

        self.folder = None
        self.meta = {}
        self.phase = "idle"         # connecting | warmup | measuring | stopping | done | error
        # Host -> radar commands (firmware allowlist: VER, ON, OFF), written by
        # the radar thread, which owns the serial port.
        self.radar_tx = deque()
        self.error = None
        self.state = {"first": {}, "devices": {}}
        self.logs = deque(maxlen=300)
        self.t_begin = None
        self.t_end = None
        self.rates = {}

        # Live buffers for the dashboard: (t since start, value...)
        self.live_radar = deque(maxlen=16 * 30)        # (t, total, heart)
        self.live_ecg = deque(maxlen=130 * 8)          # (t, mV)
        self.hr = {"h10": deque(maxlen=3000), "verity": deque(maxlen=3000),
                   "radar": deque(maxlen=3000)}
        self.latest = {}                               # distance, breath rate, ...

        self._loop = None
        self._stop = None
        self._tstop = threading.Event()
        self._thread = None

    # ------------------------------------------------------------------ API

    def start(self):
        self._thread = threading.Thread(target=self.run, daemon=True)
        self._thread.start()
        return self

    def send_radar(self, cmd):
        """Queue an allowlisted radar command: "VER", "ON" (collection mode)
        or "OFF". The board firmware rejects anything else."""
        if cmd not in ("VER", "ON", "OFF"):
            raise ValueError("radar command must be VER, ON or OFF")
        self.radar_tx.append(cmd)

    def stop(self):
        self._tstop.set()
        if self._loop is not None and self._stop is not None:
            self._loop.call_soon_threadsafe(self._stop.set)

    def is_running(self):
        return self.phase in ("connecting", "warmup", "measuring", "stopping")

    def run(self):
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        self.folder = os.path.join(self.out, "%s_%s" % (self.subject, stamp))
        os.makedirs(self.folder, exist_ok=False)
        self.t_begin = time.monotonic()
        self.meta = {
            "subject": self.subject,
            "start_wall": dt.datetime.now().astimezone().isoformat(),
            "start_host_t": self.t_begin,
            "planned_duration_s": self.duration,
            "warmup_s": self.warmup,
            "posture": self.posture,
            "radar_distance_cm": self.distance_cm,
            "notes": self.notes,
        }
        self.phase = "connecting"
        try:
            asyncio.run(self._run())
            self.phase = "done"
        except Exception as e:   # noqa: BLE001 - surface any failure to the UI
            self.error = str(e)
            self.phase = "error"
            self.log("ERROR: %s" % e)
        finally:
            self.meta["end_host_t"] = time.monotonic()
            self.meta["devices"] = self.state.get("devices", {})
            self.meta["rows"] = self._counts()
            with open(os.path.join(self.folder, META), "w") as f:
                json.dump(self.meta, f, indent=2)
            self.log("saved %s" % self.folder)

    def log(self, msg):
        line = "[%s] %s" % (time.strftime("%H:%M:%S"), msg)
        self.logs.append(line)
        if self.on_log:
            self.on_log(line)

    def snapshot(self, live=True):
        """JSON-able status for the dashboard."""
        now = time.monotonic()
        firsts = self.state["first"]
        enabled = self._enabled()
        snap = {
            "phase": self.phase,
            "error": self.error,
            "subject": self.subject,
            "session": os.path.basename(self.folder) if self.folder else None,
            "elapsed_s": (now - self.t_begin) if self.t_begin else 0.0,
            "duration_s": self.duration,
            "warmup_s": self.warmup,
            "waiting_for": [k for k in enabled if k not in firsts],
            "counts": self._counts(),
            "rates": self.rates,
            "status": {k: self.state.get(k, "-") for k in ("radar", "h10", "verity")},
            "enabled": enabled,
            "devices": self.state.get("devices", {}),
            "latest": self.latest,
            "logs": list(self.logs)[-60:],
        }
        if self.phase == "warmup" and all(k in firsts for k in enabled):
            snap["warmup_left_s"] = max(0.0, max(firsts[k] for k in enabled) + self.warmup - now)
        if self.t_end is not None:
            snap["measure_left_s"] = max(0.0, self.t_end - now)
            snap["measure_done_s"] = min(self.duration, self.duration - snap["measure_left_s"])
        if live:
            snap["live"] = {
                "radar": list(self.live_radar),
                "ecg": list(self.live_ecg),
                "hr": {k: list(v) for k, v in self.hr.items()},
            }
        return snap

    # ------------------------------------------------------------ internals

    def _t(self, mono):
        return round(mono - self.t_begin, 3)

    def _enabled(self):
        out = []
        if self.port != "none":
            out.append("radar")
        if self.h10 != "none":
            out.append("h10")
        if self.verity != "none":
            out.append("verity")
        return out

    def _counts(self):
        def rows(key):
            return [s.rows for s in self.state.get(key, ())]
        radar = rows("radar_sinks")[:1] or [0]
        ecg_rr = rows("h10_sinks") or [0, 0]
        ppi = rows("verity_sinks") or [0]
        return {"radar_phase": radar[0], "h10_ecg": ecg_rr[0], "h10_rr": ecg_rr[1],
                "verity_ppi": ppi[0]}

    def _radar_thread(self, port):
        """Read the radar board, reopening the port whenever it goes away.

        Seen on hardware: the XIAO can drop off USB mid-session (loose cable,
        weak hub port) and come back after a reboot, possibly under another
        /dev/cu.usbmodem* name; the old handle then only raises "Device not
        configured". The port is also reopened if it stays silent for
        RADAR_SILENT_S. A reboot restarts the ESP clock; session.load_radar
        splits the stream at such resets.
        """
        import serial

        state = self.state
        phase = Sink(self.folder, RADAR_PHASE)
        vitals = Sink(self.folder, RADAR_VITALS)
        rawsink = Sink(self.folder, RADAR_RAW)
        state["radar_sinks"] = (phase, vitals)
        ser, last_data, last_msg = None, time.monotonic(), None

        def note(status, msg):
            nonlocal last_msg
            state["radar"] = status
            if msg != last_msg:
                self.log(msg)
                last_msg = msg

        while not self._tstop.is_set():
            if ser is None:
                # Windows COMx is not a filesystem path; trust it as given
                usable = os.path.exists(port) or port.upper().startswith("COM")
                p = port if usable else (find_ports() or [None])[0]
                if p is None:
                    note("waiting for USB", "radar: board not on USB, waiting...")
                    time.sleep(1.0)
                    continue
                try:
                    ser = serial.Serial(p, BAUD, timeout=0.5)
                except (serial.SerialException, OSError) as e:
                    note("error: %s" % e, "radar: cannot open %s (%s), retrying" % (p, e))
                    time.sleep(1.0)
                    continue
                if p != port:
                    self.log("radar: port changed %s -> %s" % (port, p))
                    port = p
                    self.meta["radar_port"] = p
                note("open", "radar: opened %s" % p)
                last_data = time.monotonic()
            try:
                while self.radar_tx:
                    ser.write(("CMD,%s\n" % self.radar_tx.popleft()).encode())
                raw = ser.readline()
            except (serial.SerialException, OSError) as e:
                note("reconnecting", "radar: connection lost (%s), reconnecting" % e)
                try:
                    ser.close()
                except Exception:   # noqa: BLE001
                    pass
                ser = None
                time.sleep(1.0)
                continue
            host_t = time.monotonic()
            if not raw:
                if host_t - last_data > RADAR_SILENT_S:
                    note("reopening", "radar: no data for %.0f s, reopening the port" % RADAR_SILENT_S)
                    ser.close()
                    ser = None
                continue
            line = raw.decode("utf-8", errors="replace")
            if line.startswith("TX,"):          # board confirms a command it sent
                parts = line.strip().split(",")
                rawsink.write(["%.6f" % host_t, parts[1], "", "TX", 0, parts[2] if len(parts) > 2 else ""])
                self.log("radar: sent %s" % (parts[2] if len(parts) > 2 else "?"))
                continue
            if line.startswith("RW,"):          # undecoded report types, kept raw
                parts = line.strip().split(",")
                if len(parts) == 6:
                    rawsink.write(["%.6f" % host_t] + parts[1:])
                continue
            parsed = P.parse_radar_line(line)
            if parsed is None:
                continue
            kind, dev_us, frame_id, values = parsed
            if kind == "PH":
                last_data = host_t
                last_msg = None
                phase.write(["%.6f" % host_t, dev_us, "" if frame_id is None else frame_id]
                            + ["%.6g" % v for v in values])
                state["first"].setdefault("radar", host_t)
                state["radar"] = "streaming" + (" (legacy log format)" if frame_id is None else "")
                self.live_radar.append((self._t(host_t), values[0], values[2]))
            else:
                v = list(values) + [""] * (2 - len(values))
                vitals.write(["%.6f" % host_t, dev_us, kind, v[0], v[1]])
                # The module only emits phase frames once a person is in its
                # vital-sign range; otherwise it reports just a distance.
                # Make that visible instead of a bare "open".
                if kind == "DI" and host_t - last_data > NO_VITALS_S:
                    note("no vitals: target at %.0f cm" % values[1],
                         "radar: no breathing/heart phase, only distance (target at %.0f cm); "
                         "is the subject under the radar at 40-60 cm?" % values[1])
                if kind == "HR" and values[0] > 0:
                    self.hr["radar"].append((self._t(host_t), values[0]))
                elif kind == "BR":
                    self.latest["radar_breath_rpm"] = values[0]
                elif kind == "DI":
                    self.latest["radar_distance_cm"] = values[1]
        if ser is not None:
            ser.close()
        phase.close()
        vitals.close()
        rawsink.close()

    async def _polar_task(self, kind, ident):
        from bleak import BleakClient

        state, stop = self.state, self._stop
        if kind == "h10":
            ecg, rr = Sink(self.folder, H10_ECG), Sink(self.folder, H10_RR)
            sinks = (ecg, rr)
            start, stop_cmd = P.START_ECG, P.STOP_ECG
        else:
            ppi = Sink(self.folder, VERITY_PPI)
            sinks = (ppi,)
            start, stop_cmd = P.START_PPI, P.STOP_PPI
        state[kind + "_sinks"] = sinks

        def on_pmd(_, data):
            now = time.monotonic()
            host_t = "%.6f" % now
            try:
                mtype, ts_ns, ftype, compressed, payload = P.parse_pmd_frame(data)
            except ValueError:
                return
            if compressed or ftype != 0:
                state[kind] = "unsupported PMD frame type 0x%02x" % data[9]
                return
            if mtype == P.PMD_ECG and kind == "h10":
                samples = P.parse_ecg_samples(payload)
                n = len(samples)
                for j, uv in enumerate(samples):
                    ecg.write([host_t, ts_ns, j, n, uv])
                    self.live_ecg.append((self._t(now - (n - 1 - j) / P.H10_ECG_FS), uv / 1000.0))
            elif mtype == P.PMD_PPI and kind == "verity":
                samples = P.parse_ppi_samples(payload)
                n = len(samples)
                for j, (hr, pp, err, flags) in enumerate(samples):
                    ppi.write([host_t, ts_ns, j, n, hr, pp, err, flags])
                    if pp > 0 and not flags & 0x01:
                        self.hr["verity"].append((self._t(now), round(60000.0 / pp, 1)))
            else:
                return
            state["first"].setdefault(kind, now)

        def on_hr(_, data):
            now = time.monotonic()
            hr, rrs = P.parse_hr_measurement(data)
            for v in rrs:
                rr.write(["%.6f" % now, hr, "%.3f" % v])
                if v > 0:
                    self.hr["h10"].append((self._t(now), round(60000.0 / v, 1)))

        def on_control(_, data):
            resp = P.parse_control_response(data)
            if resp and resp[2] != 0:
                state[kind] = "PMD error op=%d type=%d status=%d" % resp
                self.log("%s: PMD control error %s" % (kind, resp))

        while not stop.is_set():
            state[kind] = "scanning"
            try:
                dev = await find_polar(kind, ident)
            except Exception as e:   # noqa: BLE001 - BLE stack errors are varied
                dev = None
                self.log("%s: scan failed (%s)" % (kind, e))
            if dev is None:
                self.log("%s: %s%s not found, retrying" % (kind, PREFIX[kind], " " + ident if ident else ""))
                await asyncio.sleep(2.0)
                continue
            disconnected = asyncio.Event()
            try:
                async with BleakClient(dev, disconnected_callback=lambda _: disconnected.set()) as client:
                    state[kind] = "connected"
                    self.log("%s: connected to %s" % (kind, dev.name or dev.address))
                    state["devices"][kind] = dev.name or dev.address
                    if kind == "h10":
                        await client.start_notify(P.HR_MEASUREMENT, on_hr)
                    await client.start_notify(P.PMD_CONTROL, on_control)
                    await client.start_notify(P.PMD_DATA, on_pmd)
                    await client.write_gatt_char(P.PMD_CONTROL, start, response=True)
                    state[kind] = "streaming"
                    # Watchdog: a device can accept the start command and still
                    # send nothing (seen once with H10 + Verity Sense together).
                    # If the main stream stalls, drop the link and reconnect.
                    last_rows, last_change = sinks[0].rows, time.monotonic()
                    while not stop.is_set() and not disconnected.is_set():
                        await asyncio.sleep(0.5)
                        if sinks[0].rows != last_rows:
                            last_rows, last_change = sinks[0].rows, time.monotonic()
                        elif time.monotonic() - last_change > STALL_S[kind]:
                            self.log("%s: no data for %.0f s, restarting the stream" % (kind, STALL_S[kind]))
                            state[kind] = "stalled"
                            break
                    if stop.is_set() and client.is_connected:
                        try:
                            await client.write_gatt_char(P.PMD_CONTROL, stop_cmd, response=True)
                        except Exception:   # noqa: BLE001
                            pass
            except Exception as e:   # noqa: BLE001
                self.log("%s: connection error (%s)" % (kind, e))
            if not stop.is_set():
                state[kind] = "reconnecting"
                self.log("%s: disconnected, reconnecting" % kind)
                await asyncio.sleep(2.0)
        for s in sinks:
            s.close()

    async def _run(self):
        self._loop = asyncio.get_running_loop()
        self._stop = asyncio.Event()
        if self._tstop.is_set():
            self._stop.set()

        th = None
        if self.port != "none":
            port = self.port or (find_ports() or [None])[0]
            if port is None:
                raise RuntimeError("radar: no XIAO serial port found (use --port)")
            self.meta["radar_port"] = port
            th = threading.Thread(target=self._radar_thread, args=(port,), daemon=True)
            th.start()

        tasks = []
        for kind, ident in (("h10", self.h10), ("verity", self.verity)):
            if ident != "none":
                tasks.append(asyncio.ensure_future(self._polar_task(kind, ident or None)))

        enabled = self._enabled()
        if self.warmup <= 0:
            self.t_end = self.t_begin + self.duration
            self.meta["analysis_start_host_t"] = self.t_begin
            self.phase = "measuring"
        self.log("warm-up %d s + measurement %d s -> %s" % (self.warmup, self.duration, self.folder))
        if self.verity != "none":
            self.log("note: Verity Sense sends its first PPI ~20 s after connecting")

        last_counts, last_t = self._counts(), time.monotonic()
        next_status = self.t_begin + self.status_every
        while not self._stop.is_set():
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=0.5)
            except asyncio.TimeoutError:
                pass
            t = time.monotonic()
            firsts = self.state["first"]
            if self.t_end is None:
                have_all = all(k in firsts for k in enabled)
                if have_all and self.phase == "connecting":
                    self.phase = "warmup"
                ready = have_all and t >= max(firsts[k] for k in enabled) + self.warmup
                if ready or t - self.t_begin > self.warmup + WARMUP_GRACE_S:
                    if not ready:
                        missing = [k for k in enabled if k not in firsts]
                        self.log("WARNING: still no data from %s; starting the measurement anyway"
                                 % ", ".join(missing))
                    self.t_end = t + self.duration
                    self.meta["analysis_start_host_t"] = t
                    self.phase = "measuring"
                    self.log("warm-up done -> measuring %d s" % self.duration)
            elif t >= self.t_end:
                break

            if t - last_t >= 5.0:
                counts = self._counts()
                self.rates = {k: round((counts[k] - last_counts[k]) / (t - last_t), 1) for k in counts}
                last_counts, last_t = counts, t
            if t >= next_status:
                next_status += self.status_every
                c, st = self._counts(), self.state
                if self.phase == "measuring":
                    phase = "%3.0f s left" % max(0, self.t_end - t)
                elif self.phase == "warmup":
                    phase = "warm-up %2.0f s left" % max(0, max(firsts[k] for k in enabled) + self.warmup - t)
                else:
                    phase = "warm-up, waiting for %s" % ", ".join(k for k in enabled if k not in firsts)
                self.log("radar %5d (%4.1f/s) [%s] | ECG %6d (%5.1f/s) RR %4d [%s] | PPI %4d [%s] | %s"
                         % (c["radar_phase"], self.rates.get("radar_phase", 0.0), st.get("radar", "-"),
                            c["h10_ecg"], self.rates.get("h10_ecg", 0.0), c["h10_rr"], st.get("h10", "-"),
                            c["verity_ppi"], st.get("verity", "-"), phase))

        self.phase = "stopping"
        self.log("stopping...")
        self._stop.set()
        self._tstop.set()
        if tasks:
            await asyncio.wait(tasks, timeout=10.0)
        if th:
            th.join(timeout=3.0)
        for k in ("radar", "h10", "verity"):
            if k in self.state:
                self.state[k] = "selesai"
