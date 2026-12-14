#!/usr/bin/env python3
"""Server Kuis Hitung. Tanpa dependensi, cukup: python3 server.py

Struktur data (per user, lalu per kategori soal; folder kategori baru dibuat
saat user pertama kali mencoba kategori itu):
  data/<username>/<kategori>/<sesi>.jsonl    satu baris JSON per kejadian (start, answer, end)
  data/<username>/<kategori>/ringkasan.json  total kumulatif user di kategori itu
Kategori: campur, kurang13, kurang17
Suara salah: taruh salah.mp3 / .mpeg / .mpga / .m4a / .ogg / .wav di folder ini.
"""
import json, os, re, secrets, threading, time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
HOST, PORT = "0.0.0.0", int(os.environ.get("PORT", 8000))
RE_USER = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
MODES = ("campur", "kurang13", "kurang17")
RE_SESI = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9a-f]{6}$")
RE_RANGE = re.compile(r"^bytes=(\d*)-(\d*)$")
AUDIO = (("salah.mp3", "audio/mpeg"), ("salah.mpeg", "audio/mpeg"),
         ("salah.mpga", "audio/mpeg"), ("salah.m4a", "audio/mp4"),
         ("salah.ogg", "audio/ogg"), ("salah.wav", "audio/wav"))
lock = threading.Lock()


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def user_dir(mode, u):
    # mode dari whitelist & username dari regex, jadi aman dari path traversal
    return os.path.join(DATA, u.lower(), mode)


def cari_sesi(u, sesi):
    """Cari file sesi di semua kategori. Return (mode, path) atau None."""
    for m in MODES:
        p = os.path.join(user_dir(m, u), sesi + ".jsonl")
        if os.path.exists(p):
            return m, p
    return None


def tulis(path, rec):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def hitung(path):
    total = benar = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("event") == "answer":
                total += 1
                benar += bool(r.get("benar"))
    return total, benar


def update_ringkasan(mode, u, total, benar):
    p = os.path.join(user_dir(mode, u), "ringkasan.json")
    try:
        with open(p, encoding="utf-8") as f:
            s = json.load(f)
    except (FileNotFoundError, ValueError):
        s = {"username": u, "kategori": mode, "sesi": 0, "total": 0, "benar": 0}
    s["sesi"] += 1
    s["total"] += total
    s["benar"] += benar
    s["terakhir"] = now()
    with open(p, "w", encoding="utf-8") as f:
        json.dump(s, f, ensure_ascii=False, indent=2)


class H(BaseHTTPRequestHandler):
    def kirim(self, code, obj=None, ctype="application/json", raw=None, extra=None):
        body = raw if raw is not None else json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype + ("; charset=utf-8" if "text" in ctype else ""))
        self.send_header("Content-Length", str(len(body)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def kirim_audio(self, data, ct):
        size = len(data)
        m = RE_RANGE.match(self.headers.get("Range", ""))
        if m and (m.group(1) or m.group(2)):
            if m.group(1):
                a = int(m.group(1))
                b = int(m.group(2)) if m.group(2) else size - 1
            else:
                a = max(0, size - int(m.group(2)))
                b = size - 1
            b = min(b, size - 1)
            if a > b or a >= size:
                return self.kirim(416, {"error": "Range tidak valid."},
                                  extra={"Content-Range": f"bytes */{size}"})
            return self.kirim(206, raw=data[a:b + 1], ctype=ct, extra={
                "Content-Range": f"bytes {a}-{b}/{size}",
                "Accept-Ranges": "bytes", "Cache-Control": "no-cache"})
        return self.kirim(200, raw=data, ctype=ct,
                          extra={"Accept-Ranges": "bytes", "Cache-Control": "no-cache"})

    def do_GET(self):
        p = self.path.split("?")[0]
        if p in ("/", "/index.html"):
            with open(os.path.join(BASE, "index.html"), "rb") as f:
                return self.kirim(200, raw=f.read(), ctype="text/html",
                                  extra={"Cache-Control": "no-cache"})
        if p == "/salah":
            for nama, ct in AUDIO:
                fp = os.path.join(BASE, nama)
                if os.path.exists(fp):
                    with open(fp, "rb") as f:
                        return self.kirim_audio(f.read(), ct)
        self.kirim(404, {"error": "Tidak ditemukan."})

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length", 0))
            if n > 10_000:
                return self.kirim(413, {"error": "Permintaan terlalu besar."})
            d = json.loads(self.rfile.read(n) or b"{}")
            if not isinstance(d, dict):
                raise ValueError
        except ValueError:
            return self.kirim(400, {"error": "JSON tidak valid."})

        u = d.get("username", "")
        if not isinstance(u, str) or not RE_USER.match(u):
            return self.kirim(400, {"error": "Username tidak valid."})
        path = self.path

        with lock:
            if path == "/api/start":
                mode = d.get("mode", "campur")
                if mode not in MODES:
                    return self.kirim(400, {"error": "Tipe soal tidak valid."})
                sesi = time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(3)
                os.makedirs(user_dir(mode, u), exist_ok=True)
                tulis(os.path.join(user_dir(mode, u), sesi + ".jsonl"),
                      {"event": "start", "waktu": now(), "username": u, "mode": mode})
                return self.kirim(200, {"session": sesi})

            sesi = d.get("session", "")
            ketemu = cari_sesi(u, sesi) if isinstance(sesi, str) and RE_SESI.match(sesi) else None
            if not ketemu:
                return self.kirim(400, {"error": "Sesi tidak ditemukan."})
            mode, fpath = ketemu

            if path == "/api/answer":
                dipilih, jawaban = d.get("dipilih"), d.get("jawaban")
                tulis(fpath, {
                    "event": "answer", "waktu": now(),
                    "soal": str(d.get("soal", ""))[:40],
                    "pilihan": d.get("pilihan"),
                    "dipilih": dipilih, "jawaban": jawaban,
                    "benar": dipilih == jawaban,
                })
                return self.kirim(200, {"ok": True})

            if path == "/api/end":
                total, benar = hitung(fpath)
                tulis(fpath, {"event": "end", "waktu": now(), "total": total, "benar": benar, "mode": mode})
                update_ringkasan(mode, u, total, benar)
                return self.kirim(200, {"total": total, "benar": benar})

        self.kirim(404, {"error": "Endpoint tidak ada."})

    def log_message(self, fmt, *a):
        pass


if __name__ == "__main__":
    os.makedirs(DATA, exist_ok=True)
    print(f"Kuis Hitung jalan di http://localhost:{PORT}  (data: {DATA})")
    ThreadingHTTPServer((HOST, PORT), H).serve_forever()
