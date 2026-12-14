#!/usr/bin/env python3
"""Rekam sesi baseline S2_baseline (R, baca, jeda). Jalankan dari root repo dosen."""
import argparse, datetime as dt, json, os, signal, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))

from run_session import participant_ok, PRE_S, POST_S        # noqa: E402
from hrv.recorder import Recorder                              # noqa: E402
from platform_io import speak, speech_engine                   # noqa: E402
from protocols import CONDITIONS, PROTOCOL_VERSION, build_schedule, total_seconds  # noqa: E402
from rec_common import prepare, stop_polar                     # noqa: E402
from polar_ppg import add_device_args                          # noqa: E402

COND = "S2_baseline"


def run_protocol(rec, a, status):
    log = prepare(rec, status, a.warmup, polar=a.polar, polar_address=a.polar_address,
                  alert=a.alert)
    if log is None:
        return
    time.sleep(3.0)
    t0 = time.monotonic()
    try:
        for t, kind, value, speech in build_schedule(COND, seed=a.seed):
            while time.monotonic() - t0 < t * a.scale:
                if not rec.is_running():
                    return
                time.sleep(0.02)
            log.write(kind, value)
            if speech:
                speak(speech)
            if kind != "cue":
                rec.log("protocol: %s %s" % (kind, value))
    finally:
        rec.send_radar("OFF")
        log.write("collection", "OFF")
        status["on"] = False
        stop_polar(rec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--participant", required=True)
    ap.add_argument("--warmup", type=float, default=60.0)
    ap.add_argument("--distance-cm", type=float, default=50.0)
    ap.add_argument("--port")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--notes", default="")
    ap.add_argument("--scale", type=float, default=1.0, help="skala durasi jadwal, mis. 0.05 untuk tes cepat")
    add_device_args(ap)
    a = ap.parse_args()

    ok, _ = participant_ok(a.participant)
    if not ok:
        sys.exit("participant %s missing from participants.csv or consent != yes" % a.participant)
    spec = CONDITIONS[COND]
    a.seed = a.seed if a.seed is not None else int(time.time()) % 100000
    print("\nParticipant %s, %s (%.0f s + %.0f s warm-up)\nSetup: %s" %
          (a.participant, COND, total_seconds(COND) * a.scale, a.warmup, spec["setup"]))
    if not a.yes:
        input("Press Enter to start recording ...")

    out = os.path.join(HERE, "data", a.participant)
    os.makedirs(out, exist_ok=True)
    duration = PRE_S + 3.0 + 10.0 + total_seconds(COND) * a.scale + POST_S
    rec = Recorder("%s_%s" % (a.participant, COND), duration, a.warmup, a.port, "none", "none",
                   out, spec["posture"], a.distance_cm,
                   "protocol %s %s. %s" % (PROTOCOL_VERSION, COND, a.notes), 5.0,
                   on_log=lambda line: print(line, flush=True))
    status = {"on": False}

    def shutdown(*_):
        if status.get("on"):
            rec.send_radar("OFF")
            time.sleep(0.5)
        rec.stop()
    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)
    th = threading.Thread(target=run_protocol, args=(rec, a, status), daemon=True)
    th.start()
    rec.run()
    th.join(timeout=15)
    info = {"participant": a.participant, "condition": COND, "posture": spec["posture"],
            "protocol_version": PROTOCOL_VERSION, "distance_cm": a.distance_cm, "seed": a.seed,
            "voice": speech_engine()[0], "recorded_wall": dt.datetime.now().astimezone().isoformat(),
            "recorder_phase": rec.phase, "error": status.get("error"), "notes": a.notes, "polar": a.polar}
    with open(os.path.join(rec.folder, "session_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    print("saved", rec.folder)
    return 0 if rec.phase == "done" and not status.get("error") else 1


if __name__ == "__main__":
    sys.exit(main())
