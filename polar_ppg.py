"""Perekam PPG mentah Polar Verity Sense (BLE, layanan PMD).

Dipakai dari skrip sinkron yang sudah ada (run_rec.py, rec_stress.py), atau berdiri sendiri.

Asumsi (belum diuji pada alat asli, hanya parser yang diuji dengan data sintetis):
- Verity Sense mengiklankan nama berawalan "Polar Sense".
- Aliran PPG: 55 Hz, resolusi 22 bit, 4 kanal (3 PPG + 1 ambient). Verity Sense mengirim frame terkompresi delta (0x80); frame mentah (0x00) juga didukung.
- Timestamp perangkat (ns sejak 2000-01-01) adalah waktu sampel TERAKHIR dalam frame.
- Waktu sampel di komputer (t_host) diperkirakan dari waktu kedatangan paket dikurangi
  (n-1-i)/fs. Ada jitter BLE puluhan milidetik; cukup untuk jendela 180 s, tidak untuk
  perbandingan denyut-per-denyut tanpa koreksi lanjutan. dev_ns disimpan sebagai cadangan.

Pemakaian dari skrip lain:
    from polar_ppg import PolarRecorder, add_device_args
    add_device_args(parser)                    # menambah --polar/--no-polar dan --polar-address
    pol = PolarRecorder(session_dir / "polar_ppg.csv", address=args.polar_address)
    pol.start()                                # blok sampai streaming jalan, error jika gagal
    ...
    pol.stop()
(Untuk skrip rekam radar, pemasangannya sudah ada di rec_common.py: start_polar / stop_polar.)

Berdiri sendiri:
    uv run polar_ppg.py --out polar_ppg.csv --seconds 60
"""
import argparse
import asyncio
import csv
import threading
import time
from pathlib import Path


PMD_CTRL = "fb005c81-02e7-f387-1cad-8acd2d8df0c8"
PMD_DATA = "fb005c82-02e7-f387-1cad-8acd2d8df0c8"
FS = 55
# [start, PPG, (sample rate=55), (resolusi=22), (kanal=4)]
START_PPG = bytearray([0x02, 0x01, 0x00, 0x01, 0x37, 0x00, 0x01, 0x01, 0x16, 0x00, 0x04, 0x01, 0x04])
STOP_PPG = bytearray([0x03, 0x01])
HEADER = ["t_host", "dev_ns", "ppg0", "ppg1", "ppg2", "ambient"]


def _delta_samples(body, nch=4, size=3):
    """Urai frame terkompresi (frame type 0x80): sampel acuan penuh, lalu blok delta.

    Format (dikonfirmasi dari paket nyata Verity Sense): 12 byte sampel acuan (4 kanal x 24 bit),
    lalu blok berulang [lebar bit delta][jumlah sampel][delta ter-pack LSB-first, kanal berurutan].
    Panjang blok = ceil(jumlah * kanal * lebar / 8) byte. Sampel acuan ikut dihitung sebagai sampel.
    """
    if len(body) < nch * size:
        return []
    cur = [int.from_bytes(body[j * size:(j + 1) * size], "little", signed=True) for j in range(nch)]
    out = [list(cur)]
    off = nch * size
    while off + 2 <= len(body):
        w, cnt = body[off], body[off + 1]
        off += 2
        nbytes = (cnt * nch * w + 7) // 8
        if off + nbytes > len(body):
            break                                  # blok terpotong: buang sisanya
        bits = int.from_bytes(body[off:off + nbytes], "little")
        mask, sign = (1 << w) - 1, (1 << (w - 1)) if w else 0
        for i in range(cnt):
            for j in range(nch):
                d = (bits >> ((i * nch + j) * w)) & mask
                if d & sign:
                    d -= 1 << w
                cur[j] += d
            out.append(list(cur))
        off += nbytes
    return out


def parse_ppg(data, arrival, fs=FS):
    """Ubah satu paket PMD jadi daftar baris [t_host, dev_ns, ppg0, ppg1, ppg2, ambient].

    Mendukung frame mentah (0x00) dan terkompresi delta (0x80). Mengembalikan [] untuk paket lain.
    """
    if len(data) < 10 or data[0] != 0x01 or (data[9] & 0x7F) != 0x00:
        return []
    dev_last = int.from_bytes(data[1:9], "little")
    body = bytes(data[10:])
    if data[9] & 0x80:
        samples = _delta_samples(body)
    else:
        n = len(body) // 12
        samples = [[int.from_bytes(body[i * 12 + j * 3: i * 12 + j * 3 + 3], "little", signed=True)
                    for j in range(4)] for i in range(n)]
    n = len(samples)
    rows = []
    for i, ch in enumerate(samples):
        back = (n - 1 - i) / fs
        rows.append([arrival - back, dev_last - int(back * 1e9), *ch])
    return rows


class PolarRecorder:
    def __init__(self, out_csv, address=None, scan_timeout=15.0):
        self.out_csv = Path(out_csv)
        self.address = address
        self.scan_timeout = scan_timeout
        self.n_samples = 0
        self.last_rx = None          # waktu (monotonic) paket data terakhir
        self.disconnected = False
        self._ready = threading.Event()
        self._err = None
        self._loop = None
        self._stop_evt = None
        self._thread = None

    def start(self):
        self._thread = threading.Thread(target=lambda: asyncio.run(self._main()), daemon=True)
        self._thread.start()
        if not self._ready.wait(self.scan_timeout + 20):
            raise RuntimeError("Polar: waktu tunggu koneksi habis")
        if self._err:
            raise self._err

    def wait_for_samples(self, n=110, timeout=10.0):
        """Tunggu sampai n sampel PPG benar-benar masuk (110 = sekitar 2 s). True jika tercapai."""
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            if self.n_samples >= n:
                return True
            time.sleep(0.1)
        return self.n_samples >= n

    def healthy(self, timeout=3.0):
        """False jika terputus, error, atau tidak ada paket data lebih dari `timeout` detik."""
        if self.disconnected or self._err:
            return False
        return self.last_rx is not None and time.monotonic() - self.last_rx <= timeout

    def stop(self):
        if self._loop and self._stop_evt:
            self._loop.call_soon_threadsafe(self._stop_evt.set)
        if self._thread:
            self._thread.join(15)

    async def _main(self):
        from bleak import BleakClient, BleakScanner   # impor di sini: mode tanpa Polar tidak butuh bleak
        self._loop = asyncio.get_running_loop()
        self._stop_evt = asyncio.Event()
        f = None
        try:
            dev = self.address
            if not dev:
                dev = await BleakScanner.find_device_by_filter(
                    lambda d, ad: bool(d.name) and d.name.startswith("Polar Sense"),
                    timeout=self.scan_timeout)
                if dev is None:
                    raise RuntimeError("Polar: Verity Sense tidak ditemukan (nyalakan, pakai di lengan)")
            self.out_csv.parent.mkdir(parents=True, exist_ok=True)
            f = open(self.out_csv, "w", newline="")
            w = csv.writer(f)
            w.writerow(HEADER)
            ctrl_reply = asyncio.Queue()

            def on_ctrl(_, data):
                ctrl_reply.put_nowait(bytes(data))

            def on_data(_, data):
                rows = parse_ppg(data, time.time())
                if rows:
                    self.last_rx = time.monotonic()
                    w.writerows(rows)
                    f.flush()
                    self.n_samples += len(rows)

            async with BleakClient(dev, disconnected_callback=lambda _c: setattr(self, "disconnected", True)) as cli:
                await cli.start_notify(PMD_CTRL, on_ctrl)
                await cli.start_notify(PMD_DATA, on_data)
                await cli.write_gatt_char(PMD_CTRL, START_PPG, response=True)
                reply = await asyncio.wait_for(ctrl_reply.get(), 10)
                # balasan: [0xF0, op, tipe, status, ...]; status 0 = sukses
                if len(reply) < 4 or reply[3] != 0:
                    raise RuntimeError(f"Polar: perintah mulai PPG ditolak, balasan={reply.hex()}")
                self._ready.set()
                await self._stop_evt.wait()
                try:
                    await cli.write_gatt_char(PMD_CTRL, STOP_PPG, response=True)
                except Exception:
                    pass
        except Exception as e:  # noqa: BLE001
            self._err = e
        finally:
            if f:
                f.close()
            self._ready.set()


def add_device_args(ap):
    """Radar selalu dipakai; Polar bisa dimatikan dengan --no-polar."""
    ap.add_argument("--polar", action=argparse.BooleanOptionalAction, default=True,
                    help="rekam Polar Verity Sense bersama radar (matikan dengan --no-polar)")
    ap.add_argument("--polar-address", default=None, help="alamat BLE Verity Sense (kosong = cari otomatis)")
    ap.add_argument("--alert", choices=["voice", "beep", "off"], default="voice",
                    help="peringatan jika radar/Polar berhenti mengirim data di tengah rekaman")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="polar_ppg.csv")
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--polar-address", default=None)
    a = ap.parse_args()
    rec = PolarRecorder(a.out, address=a.polar_address)
    rec.start()
    print("Polar merekam PPG ...")
    time.sleep(a.seconds)
    rec.stop()
    print(f"Selesai: {rec.n_samples} sampel ({rec.n_samples / a.seconds:.1f} Hz) -> {a.out}")
