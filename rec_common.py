import csv, os, threading, time
from run_session import EventLog, radar_version, wait_for, EXPECTED_VERSION, PRE_S
from hrv.session import RADAR_RAW


def tiles_flowing(folder, n=20):
    p = os.path.join(folder, RADAR_RAW)
    if not os.path.exists(p):
        return False
    c = 0
    with open(p) as f:
        for line in f:
            q = line.strip().split(",")
            if len(q) == 6 and q[3] == "0A32":
                c += 1
                if c >= n:
                    return True
    return False


TEKS = {("radar", "putus"): "Peringatan. Radar tidak mengirim data.",
        ("radar", "pulih"): "Radar pulih.",
        ("polar", "putus"): "Peringatan. Polar terputus.",
        ("polar", "pulih"): "Polar pulih."}


def bunyikan(teks, mode):
    """voice = TTS dari platform_io.speak (jika ada), beep = bel terminal, off = diam. Selalu dicetak."""
    print("PERINGATAN: " + teks, flush=True)
    if mode == "off":
        return
    if mode == "voice":
        try:
            from platform_io import speak
            speak(teks)
            return
        except Exception:                        # noqa: BLE001
            pass
    print("\a", end="", flush=True)


class Watchdog(threading.Thread):
    """Pantau radar dan Polar selama collection ON; bunyikan peringatan jika salah satunya berhenti.

    Asumsi: radar dianggap berhenti jika radar_raw.csv tidak bertambah ukurannya selama
    `radar_timeout` detik (dugaan: Recorder menulis file sering; belum dicoba saat radar dicabut).
    Polar dianggap berhenti jika PolarRecorder.healthy() False. Peringatan diulang tiap `repeat` detik
    selama masalah berlanjut, dan satu pesan "pulih" saat normal lagi. Kejadian dicatat ke alerts.csv
    (host_t monotonic seperti events.csv, plus waktu unix) supaya segmen buruk bisa dibuang saat analisis.
    """
    def __init__(self, rec, status, alert="voice", poll=1.0, radar_timeout=6.0,
                 polar_timeout=3.0, repeat=15.0):
        super().__init__(daemon=True)
        self.rec, self.status, self.alert = rec, status, alert
        self.poll, self.radar_timeout, self.polar_timeout, self.repeat = poll, radar_timeout, polar_timeout, repeat
        self._halt = threading.Event()
        self.ok = {"radar": True, "polar": True}
        self.last_alert = {}
        self._size, self._last_grow = None, time.monotonic()

    def _radar_ok(self, now):
        try:
            size = os.path.getsize(os.path.join(self.rec.folder, RADAR_RAW))
        except OSError:
            size = -1
        if size != self._size:
            self._size, self._last_grow = size, now
        return now - self._last_grow <= self.radar_timeout

    def _polar_ok(self):
        pol = getattr(self.rec, "polar", None)
        return pol is None or pol.healthy(self.polar_timeout)

    def _catat(self, nama, kejadian):
        p = os.path.join(self.rec.folder, "alerts.csv")
        baru = not os.path.exists(p)
        with open(p, "a", newline="") as f:
            w = csv.writer(f)
            if baru:
                w.writerow(["host_t", "wall", "alat", "kejadian"])
            w.writerow(["%.6f" % time.monotonic(), "%.3f" % time.time(), nama, kejadian])

    def _perbarui(self, nama, ok, now):
        if ok and not self.ok[nama]:
            self.ok[nama] = True
            self._catat(nama, "pulih")
            bunyikan(TEKS[(nama, "pulih")], self.alert)
        elif not ok:
            if self.ok[nama]:
                self.ok[nama] = False
                self._catat(nama, "putus")
            elif now - self.last_alert.get(nama, 0) < self.repeat:
                return
            self.last_alert[nama] = now
            bunyikan(TEKS[(nama, "putus")], self.alert)

    def run(self):
        while not self._halt.wait(self.poll):
            now = time.monotonic()
            if not self.status.get("on"):
                self._last_grow = now            # di luar collection: jangan dinilai
                continue
            self._perbarui("radar", self._radar_ok(now), now)
            self._perbarui("polar", self._polar_ok(), now)

    def stop(self):
        self._halt.set()
        self.join(3)


def stop_watchdog(rec):
    w = getattr(rec, "watchdog", None)
    if w is not None:
        rec.watchdog = None
        w.stop()


def start_polar(rec, log, status, address=None):
    """Mulai perekam Polar Verity Sense ke folder sesi (polar_ppg.csv). True jika berhasil."""
    try:
        from polar_ppg import PolarRecorder      # impor di sini agar mode --no-polar tidak butuh bleak
        pol = PolarRecorder(os.path.join(rec.folder, "polar_ppg.csv"), address=address)
        pol.start()
        if not pol.wait_for_samples():
            pol.stop()
            raise RuntimeError("tersambung tetapi data PPG tidak mengalir (cek sensor menempel di lengan)")
    except Exception as e:                       # noqa: BLE001
        status["error"] = "Polar gagal: %s" % e
        return False
    print("Polar OK: data PPG mengalir", flush=True)
    rec.polar = pol
    log.write("polar", "ON")
    return True


def stop_polar(rec):
    """Hentikan pemantau dan Polar jika berjalan. Aman dipanggil berulang atau tanpa Polar."""
    stop_watchdog(rec)
    pol = getattr(rec, "polar", None)
    if pol is not None:
        rec.polar = None
        pol.stop()
        print("Polar: %d sampel PPG tersimpan" % pol.n_samples, flush=True)


def prepare(rec, status, warmup, say=lambda m: None, polar=False, polar_address=None, alert="off"):
    """Tunggu radar siap, cek versi, nyalakan collection, pastikan tile mengalir.
    Return EventLog, atau None (status['error'] terisi, rekaman dihentikan)."""
    say("menunggu data radar (peserta di 40-60 cm)")
    if not wait_for(rec, lambda: rec.phase == "measuring", warmup + 180):
        status["error"] = "radar tidak mengirim data fase; cek jarak 40-60 cm dan kabel USB"
        rec.stop()
        return None
    log = EventLog(rec.folder)
    say("cek versi radar")
    rec.send_radar("VER")
    if not wait_for(rec, lambda: radar_version(rec.folder) is not None, 5):
        status["error"] = "radar tidak membalas VER"
        rec.stop()
        return None
    ver = radar_version(rec.folder)
    log.write("radar_version", ver)
    if ver != EXPECTED_VERSION:
        status["error"] = "versi radar %s (diharapkan %s)" % (ver, EXPECTED_VERSION)
        rec.stop()
        return None
    if polar:
        say("menyambung Polar Verity Sense")
        if not start_polar(rec, log, status, polar_address):
            rec.stop()
            return None
    time.sleep(PRE_S)
    say("menyalakan collection")
    rec.send_radar("ON")
    log.write("collection", "ON")
    log.write("wall", "%.3f" % time.time())      # jangkar: host_t monotonik <-> waktu unix
    status["on"] = True
    say("memastikan data mengalir")
    if not wait_for(rec, lambda: tiles_flowing(rec.folder), 15):
        status["error"] = "collection ON tetapi data tile tidak mengalir"
        rec.send_radar("OFF")
        log.write("collection", "OFF")
        status["on"] = False
        stop_polar(rec)
        time.sleep(1.5)
        rec.stop()
        return None
    if alert != "off":
        rec.watchdog = Watchdog(rec, status, alert)
        rec.watchdog.start()
    return log
