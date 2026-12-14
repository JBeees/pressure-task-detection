#!/usr/bin/env python3
"""Pengendali rekaman sesi stres (S2_kuis). Jalankan sebelum peserta membuka app kuis."""
import argparse, datetime as dt, json, os, re, sys, threading, time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))

from run_session import participant_ok, POST_S      # noqa: E402
from hrv.recorder import Recorder                    # noqa: E402
from protocols import PROTOCOL_VERSION              # noqa: E402
from rec_common import prepare, stop_polar           # noqa: E402
from polar_ppg import add_device_args                # noqa: E402

COND = "S2_kuis"
MAX_S = 2400.0
RE_ID = re.compile(r"^[A-Za-z0-9_-]{1,32}$")


class Ctl:
    def __init__(self, a):
        self.a = a
        self.lock = threading.Lock()
        self.state, self.msg, self.folder = "idle", "", None
        self.rec = None
        self.status = {"on": False}
        self.stop_evt = threading.Event()
        self.log = None

    def snapshot(self):
        return {"state": self.state, "msg": self.msg, "folder": self.folder}

    def _say(self, m):
        self.msg = m

    def start(self, participant):
        with self.lock:
            if self.state in ("preparing", "ready"):
                return
            ok = bool(RE_ID.match(participant or "")) and participant_ok(participant)[0]
            if not ok:
                self.state = "error"
                self.msg = "ID '%s' tidak ada di participants.csv atau consent bukan yes" % participant
                return
            self.state, self.msg, self.folder = "preparing", "memulai perekam", None
            self.status = {"on": False}
            self.stop_evt.clear()
            threading.Thread(target=self._session, args=(participant,), daemon=True).start()

    def mark(self, kind, value):
        if self.log is not None and self.state == "ready" \
           and kind in ("block_start", "block_end") \
           and value in ("kurang13", "campur", "kurang17"):
            with self.lock:
                self.log.write(kind, value)

    def stop(self):
        self.stop_evt.set()

    def abort(self):
        self.stop_evt.set()
        if self.rec is not None and self.status.get("on"):
            self.rec.send_radar("OFF")
            time.sleep(0.5)
            self.rec.stop()
        stop_polar(self.rec)

    def _finish(self, rec, participant, error):
        info = {"participant": participant, "condition": COND, "posture": "duduk",
                "protocol_version": PROTOCOL_VERSION, "distance_cm": self.a.distance_cm,
                "recorded_wall": dt.datetime.now().astimezone().isoformat(),
                "recorder_phase": rec.phase, "error": error, "polar": self.a.polar}
        try:
            with open(os.path.join(rec.folder, "session_info.json"), "w") as f:
                json.dump(info, f, indent=2)
            print("saved", rec.folder, flush=True)
        except (OSError, TypeError, AttributeError):
            pass
        self.state = "error" if error else "done"
        self.msg = error or "selesai"

    def _session(self, participant):
        a = self.a
        out = os.path.join(HERE, "data", participant)
        os.makedirs(out, exist_ok=True)
        rec = self.rec = Recorder("%s_%s" % (participant, COND), MAX_S, a.warmup, a.port, "none", "none",
                                  out, "duduk", a.distance_cm,
                                  "protocol %s %s" % (PROTOCOL_VERSION, COND), 5.0,
                                  on_log=lambda line: print(line, flush=True))
        th = threading.Thread(target=rec.run, daemon=True)
        th.start()
        log = prepare(rec, self.status, a.warmup, say=self._say,
                      polar=a.polar, polar_address=a.polar_address, alert=a.alert)
        if log is None:
            th.join(20)
            self._finish(rec, participant, self.status.get("error") or "gagal menyiapkan perangkat")
            return
        self.folder = rec.folder
        self.log = log
        self.state, self.msg = "ready", "perangkat siap"
        self.stop_evt.wait(MAX_S)
        rec.send_radar("OFF")
        log.write("collection", "OFF")
        self.status["on"] = False
        stop_polar(rec)
        time.sleep(POST_S)
        rec.stop()
        th.join(30)
        self._finish(rec, participant, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--http-port", type=int, default=8001)
    ap.add_argument("--warmup", type=float, default=20.0)
    ap.add_argument("--distance-cm", type=float, default=50.0)
    ap.add_argument("--port", help="port serial radar (default: auto)")
    add_device_args(ap)
    a = ap.parse_args()
    ctl = Ctl(a)

    class H(BaseHTTPRequestHandler):
        def _send(self, obj, code=200):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Access-Control-Allow-Methods", "GET,POST,OPTIONS")
            self.end_headers()

        def do_GET(self):
            if self.path == "/status":
                return self._send(ctl.snapshot())
            self._send({"error": "tidak ada"}, 404)

        def do_POST(self):
            try:
                n = int(self.headers.get("Content-Length", 0))
                d = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                return self._send({"error": "JSON tidak valid"}, 400)
            if self.path == "/start":
                ctl.start(d.get("participant", ""))
            elif self.path == "/stop":
                ctl.stop()
            elif self.path == "/mark":
                ctl.mark(d.get("kind"), d.get("value"))
            else:
                return self._send({"error": "tidak ada"}, 404)
            self._send(ctl.snapshot())

        def log_message(self, *args):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", a.http_port), H)
    print("Pengendali rekam siap di http://127.0.0.1:%d" % a.http_port, flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        ctl.abort()


if __name__ == "__main__":
    main()
