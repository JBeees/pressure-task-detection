#!/usr/bin/env python3
"""Uji real time LIVE: baca folder sesi yang sedang direkam, prediksi tiap 30 detik. Opsi 1: ikut penanda blok.

Taruh di folder yang sama dengan analyze_radar.py dan replay_radar.py. Jalankan sebagai proses TERPISAH
dari perekam (jangan di dalam run_rec.py / rec_stress.py): skrip ini hanya MEMBACA folder sesi.

    # CARA PALING MUDAH: jalankan SEBELUM merekam, lalu biarkan. Skrip menunggu folder sesi baseline muncul,
    # memprosesnya sampai selesai, lalu menunggu folder sesi kuis dan memprosesnya (memakai kalibrasi baseline).
    uv run live_radar.py --watch data/P06

    # atau satu sesi saja, pada folder yang sudah ada:
    uv run live_radar.py data/P06/P06_S2_baseline_<waktu>     # kalibrasi dari 20 jendela baca pertama -> calib_live.json
    uv run live_radar.py data/P06/P06_S2_kuis_<waktu>         # memakai calib_live.json dari sesi baseline

Bisa juga dicoba pada folder yang sudah selesai (hasilnya mirip replay_radar.py), urutan: baseline dulu, lalu kuis.

    # replay folder yang sudah selesai:
    uv run live_radar.py --replay data/P04                # langsung semua (cepat)
    uv run live_radar.py --replay data/P04 --speed 1      # data dilepas bertahap mengikuti jam rekaman (real time)
    uv run live_radar.py --replay data/P04 --speed 10     # sama, 10x lebih cepat (peringatan "LEBIH LAMBAT" ikut menyesuaikan)
    uv run live_radar.py --replay data/P04 --speed 1 --visible-lag 2   # baris baru terlihat 2 s (jam rekaman) setelah host_t-nya

Aturan sama dengan replay_radar.py: jendela 180 s tiap 30 s di dalam blok baca / blok stres (penanda dari events.csv);
radar_beats hanya diberi data sampai saat itu; detak dikunci setelah --lag detik; fitur hanya dari detak terkunci.
Label dari blok hanya ditampilkan sebagai pembanding, tidak masuk model.

Batasan: lonjakan jam sensor (board radar reboot di tengah rekaman) belum ditangani.
"""
import argparse
import csv
import json
import os
import sys
import time

import joblib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "lib"))
import analyze_radar as AR                               # noqa: E402
import studylib as SL                                    # noqa: E402
import qc_radar as QC                                    # noqa: E402
from hrv.session import RADAR_RAW, fit_clock, session_start   # noqa: E402

F = ["mean_ibi", "ibi_slope", "rsa_lnhf"]
def linear_parts(model):
    """(scaler, clf) jika model = StandardScaler + estimator linear; selain itu None."""
    if not hasattr(model, "steps"):
        return None
    sc, clf = model[0], model[-1]
    if hasattr(sc, "mean_") and hasattr(clf, "coef_"):
        return sc, clf
    return None


def explain(parts, x, feats):
    """Kontribusi tiap fitur terhadap skor (satuan logit, relatif terhadap rata-rata data latih)."""
    sc, clf = parts
    zs = (x[0] - sc.mean_) / sc.scale_
    return dict(zip(feats, clf.coef_[0] * zs))


def by_base(contrib):
    """Gabungkan fitur konteks: mean_ibi, mean_ibi_m10 -> mean_ibi (jumlah kontribusi)."""
    out = {f: 0.0 for f in F}
    for k, v in contrib.items():
        out[next(f for f in F if k == f or k.startswith(f + "_m"))] += v
    return out

class TileReader:
    """Baca radar_raw.csv bertahap (hanya byte baru); pasangkan tile A/C seperti SL.load_tiles."""

    def __init__(self, folder):
        self.path = os.path.join(folder, RADAR_RAW)
        self.pos, self.buf = 0, b""
        self.frames, self.i = [], 0
        self.fdev, self.fhost = [], []
        self.t, self.A, self.C = [], [], []
        self.folder, self.t_start = folder, None

    def _read_new(self):
        """Byte baru sejak poll terakhir (di ReplayReader: baris yang sudah 'terjadi' menurut jam replay)."""
        if not os.path.exists(self.path):
            return b""
        with open(self.path, "rb") as f:
            f.seek(self.pos)
            data = f.read()
        self.pos += len(data)
        return data

    def poll(self):
        data = self._read_new()
        if not data:
            return 0
        lines = (self.buf + data).split(b"\n")
        self.buf = lines.pop()                      # baris terakhir bisa belum lengkap
        n_new = 0
        for raw in lines:
            q = raw.decode("ascii", "ignore").strip().split(",")
            if len(q) != 6 or q[3] not in ("0A32", "0A34"):
                continue
            try:
                host, dev, fid = float(q[0]), float(q[1]) * 1e-6, int(float(q[2]))
            except ValueError:
                continue
            self.fdev.append(dev)                     # seperti load_tiles: semua baris 0A32/0A34 ikut fit_clock
            self.fhost.append(host)
            try:
                b = bytes.fromhex(q[5].strip())
            except ValueError:
                continue
            if len(b) != SL.ROWS * SL.BINS * 4:
                continue
            v = np.frombuffer(b, dtype="<i2").astype(float).reshape(SL.ROWS, SL.BINS, 2)
            z = v[:, :1, 0] + 1j * v[:, :1, 1]       # radar_beats hanya memakai kolom Doppler nol
            self.frames.append((dev, q[3], z, fid))
            n_new += 1
        while self.i < len(self.frames) - 1:
            (t1, ty1, v1, i1), (t2, ty2, v2, i2) = self.frames[self.i], self.frames[self.i + 1]
            if ty1 == "0A32" and ty2 == "0A34" and (i2 - i1) % 65536 == 1 and abs(t2 - t1) < 0.2:
                self.t.append(t1)
                self.A.append(v1)
                self.C.append(v2)
                self.i += 2
            else:
                self.i += 1
        return n_new

    def arrays(self):
        """t (detik jam sensor sejak frame pertama), A, C, dan conv(host_t) -> detik jam sensor."""
        fd, fh = np.array(self.fdev), np.array(self.fhost)
        clock = fit_clock(fd, fh)                    # dev -> host, persis seperti load_tiles
        if self.t_start is None:
            self.t_start = session_start(self.folder)  # asal waktu sesi, sama dengan replay
        t0s = self.t_start
        t = clock(np.array(self.t)) - t0s            # waktu frame di jam komputer

        def conv(h):
            return h - t0s
        return t, np.array(self.A), np.array(self.C), conv

    def times_until(self, T):
        """Waktu semua pasangan (jam sesi), fit_clock hanya dari frame berhost_t <= T (jam sesi).
        Hasilnya tidak bergantung pada seberapa jauh data sudah terbaca."""
        fd, fh = np.array(self.fdev), np.array(self.fhost)
        if self.t_start is None:
            self.t_start = session_start(self.folder)
        m = fh <= T + self.t_start
        clock = fit_clock(fd[m], fh[m])
        return clock(np.array(self.t)) - self.t_start


def _host(line):
    try:
        return float(line.split(b",", 1)[0])
    except ValueError:
        return None


class ReplayReader(TileReader):
    """Seperti TileReader, tetapi file yang sudah selesai dilepas bertahap mengikuti jam rekaman (host_t),
    dipercepat --speed kali. Jalurnya sama dengan --watch: fit_clock dan penanda blok hanya melihat data yang
    sudah 'terjadi'."""

    def __init__(self, folder, speed=1.0, vis_lag=0.0):
        super().__init__(folder)
        self.speed = speed
        self.vis_lag = vis_lag                       # detik jam rekaman: baris baru terlihat pembaca setelah selisih ini
        self.lines, self.k = None, 0
        self.host0 = self.wall0 = None

    def sim_host(self):
        """Waktu host (jam rekaman) yang sudah 'terjadi' pada replay."""
        if self.wall0 is None:
            return -np.inf
        return self.host0 + (time.time() - self.wall0) * self.speed

    def visible_host(self):
        """Waktu host terbaru yang SUDAH TERLIHAT pembaca = sim_host - vis_lag (meniru latensi tulis perekam)."""
        return self.sim_host() - self.vis_lag

    @property
    def finished(self):
        return self.lines is not None and self.k >= len(self.lines)

    def _read_new(self):
        if self.lines is None:
            if not os.path.exists(self.path):
                return b""
            with open(self.path, "rb") as f:
                self.lines = f.read().split(b"\n")
        if self.wall0 is None:
            for l in self.lines:
                h = _host(l)
                if h is not None:
                    self.host0, self.wall0 = h, time.time()
                    break
            else:
                return b""
        limit, out = self.visible_host(), []
        while self.k < len(self.lines):
            h = _host(self.lines[self.k])
            if h is not None and h > limit:
                break
            out.append(self.lines[self.k])
            self.k += 1
        return b"\n".join(out) + b"\n" if out else b""


def read_blocks(folder, until=np.inf):
    """Awal/akhir blok dari events.csv (host_t), hanya yang host_t <= until. Blok yang belum selesai tidak punya akhir."""
    st, en = {}, {}
    p = os.path.join(folder, "events.csv")
    if os.path.exists(p):
        try:
            with open(p, newline="") as f:
                for r in csv.DictReader(f):
                    try:
                        h = float(r.get("host_t"))
                    except (TypeError, ValueError):
                        continue
                    if h > until:                                    # belum terjadi pada jam replay
                        continue
                    kind, val = r.get("kind"), r.get("value")
                    if val not in AR.BLOCKS:
                        continue
                    if kind == "block_start":
                        st.setdefault(val, h)
                    elif kind == "block_end":
                        en[val] = h
        except OSError:
            pass
    return st, en


def make_tracks(st, en):
    """{nama: (awal, akhir)}; tiga tes hitung digabung jadi satu blok stres seperti analyze_radar.py."""
    out = {}
    if "baca" in st:
        out["baca"] = (st["baca"], en.get("baca", np.inf))
    tests = [n for n in st if AR.BLOCKS[n][0] == 1 and n != "stres"]
    if tests:
        running = any(n not in en for n in tests)
        out["stres"] = (min(st[n] for n in tests), np.inf if running else max(en[n] for n in tests))
    return out


def find_session(watch_dir, key, since):
    """Folder sesi terbaru yang namanya memuat `key` dan dibuat/diubah sesudah `since` (waktu unix)."""
    if not os.path.isdir(watch_dir):
        return None
    cands = []
    for d in os.listdir(watch_dir):
        p = os.path.join(watch_dir, d)
        if key in d and os.path.isdir(p) and os.stat(p).st_mtime >= since:
            cands.append(p)
    return max(cands, key=lambda c: os.stat(c).st_mtime) if cands else None


def wait_for_session(watch_dir, key, since, poll=2.0):
    print(f"menunggu folder sesi '{key}' di {watch_dir} ... (Ctrl-C untuk berhenti)", flush=True)
    while True:
        p = find_session(watch_dir, key, since)
        if p:
            return p
        time.sleep(poll)


def run_one(folder, role, a, M, calib_path):
    feats = M["feats"]
    ctx = sorted({int(f.rsplit("_m", 1)[1]) for f in feats if "_m" in f})
    overlap = max(a.win // a.step - 1, 0)
    base = os.path.basename(folder)

    mu = sd = None
    if role == "kuis":
        if not os.path.exists(calib_path):
            raise SystemExit(f"belum ada {calib_path}; jalankan dulu sesi baseline")
        with open(calib_path) as f:
            c = json.load(f)
        if c.get("norm") != a.norm or c.get("warm") != a.warm or c.get("nonoverlap", False) != a.nonoverlap:
            raise SystemExit(f"kalibrasi di {calib_path} dibuat dengan norm/warm yang berbeda")
        mu, sd = np.array([c["mu"][k] for k in F]), np.array([c["sd"][k] for k in F])
        print(f"kalibrasi dibaca dari {calib_path}")
    print(f"sesi: {folder} | peran: {role} | fitur model: {feats} | jeda: {a.lag:.0f} s", flush=True)

    reader = ReplayReader(folder, a.speed, a.visible_lag) if (a.replay and a.speed > 0) else TileReader(folder)
    paced = isinstance(reader, ReplayReader)
    speed = a.speed if paced else 1.0
    parts = linear_parts(M["model"])
    if parts is None:
        print("model bukan linear (scaler + coef_): XAI dilewati", flush=True) 
    nxt = {"baca": 0, "stres": 0}
    done = set()
    committed, last = np.array([]), -np.inf
    raw_hist, z_hist, results, qc_log = [], [], [], []
    n_ok = 0
    last_new = time.time()

    try:
        while True:
            if reader.poll():
                last_new = time.time()
            idle = reader.finished if paced else (len(reader.t) > 0 and (time.time() - last_new) > a.idle)
            progressed = False
            if len(reader.t) >= 200:
                t_arr, A_arr, C_arr, conv = reader.arrays()
                t_now = float(t_arr[-1])
                trk = make_tracks(*read_blocks(folder, reader.visible_host() if paced else np.inf))
                while True:
                    cand = []
                    for name, (b0h, b1h) in trk.items():
                        if name in done:
                            continue
                        b1 = conv(b1h) if np.isfinite(b1h) else np.inf
                        cand.append((conv(b0h) + nxt[name] * a.step, name, b1))
                    if not cand:
                        break
                    w, name, b1 = min(cand)
                    if w + a.win > b1 + 1.0:
                        if not idle and t_now < b1 + 15.0:
                            print(f"  [tunggu] {name} w={w:.0f} b1={b1:.0f} t_now={t_now:.0f}", flush=True)
                            break
                        print(f"  [tutup] {name} w={w:.0f} b1={b1:.0f} t_now={t_now:.0f} idle={idle}", flush=True)
                        done.add(name)
                        continue
                    if not ((w + a.win + a.lag <= t_now) or (idle and w + a.win <= t_now + 1.0)):
                        break
                    nxt[name] += 1
                    progressed = True
                    T = min(w + a.win + a.lag, t_now)
                    edge = min(w + a.win, T)
                    t_fit = reader.times_until(T)
                    n = int(np.searchsorted(t_fit, T, side="right"))
                    if n < 200:
                        continue
                    i0 = 0                                                         # buffer geser: hanya [T - buf, T]
                    if a.buf > 0:
                        i0 = int(np.searchsorted(t_fit[:n], T - a.buf, side="left"))
                        if n - i0 < 200:
                            i0 = max(0, n - 200)
                    t0c = time.time()
                    try:
                        bt, info = SL.radar_beats(t_fit[i0:n], A_arr[i0:n], C_arr[i0:n])   # hanya data [T-buf, T]
                    except Exception as e:                                         # noqa: BLE001
                        print(f"  jendela {name} t={w:.0f}: radar_beats gagal ({e})", flush=True)
                        continue
                    dt_c = time.time() - t0c
                    shift_ms = None                                                # diagnostik sambungan buffer
                    if i0 > 0 and len(committed) > 1:
                        ov = bt[(bt > last - 60.0) & (bt <= last)]
                        cc = committed[committed > last - 60.0]
                        if len(ov) and len(cc) > 1:
                            j = np.clip(np.searchsorted(cc, ov), 1, len(cc) - 1)
                            shift_ms = float(np.median(np.minimum(np.abs(ov - cc[j - 1]), np.abs(ov - cc[j]))) * 1000.0)
                    new = bt[(bt > last) & (bt <= edge)]
                    if len(new):
                        committed = np.concatenate([committed, new])
                        last = float(new.max())
                    nt, nibi = SL.nn_intervals(committed)
                    nibi = nibi * 1000.0
                    m = (nt >= w) & (nt < w + a.win)
                    ft = AR.features(nt[m], nibi[m]) if m.sum() >= a.min_beats * a.win else None
                    if not ft:
                        print(f"  jendela {name} t={w:.0f}: IBI valid kurang, dilewati", flush=True)
                        continue
                    q = QC.window_qc(info, nt, nibi, committed, w, a.win)
                    qc_log.append({"session": base, "block": name, "t": w, "emit_t": T, **q})
                    if a.qc and not q["qc_ok"]:
                        print(f"  jendela {name} t={w:.0f}: gagal QC ({QC.why(q)}), dilewati", flush=True)
                        continue
                    n_ok += 1
                    raw = np.array([ft[f] for f in F])
                    raw_hist.append(raw)
                    label = AR.BLOCKS[name][0]
                    note, pred, skor, contrib = "", None, None, None
                    if mu is None:                                   # sesi baseline: kalibrasi berjalan
                        if len(raw_hist) == a.warm:
                            W = np.array(raw_hist)
                            Ws = W[::max(a.win // a.step, 1)] if a.nonoverlap else W
                            if a.norm == "calib-mad":
                                mu = np.median(Ws, axis=0)
                                sd = 1.4826 * np.median(np.abs(Ws - mu), axis=0) + 1e-9
                            else:
                                mu = Ws.mean(0)
                                sd = Ws.std(0, ddof=1) + 1e-9 if a.norm == "calib-s" else np.ones(len(F))
                            z_hist = [(r - mu) / sd for r in raw_hist]
                            with open(calib_path, "w") as f:
                                json.dump({"norm": a.norm, "warm": a.warm, "nonoverlap": a.nonoverlap, "model": a.model,"mu": dict(zip(F, mu.tolist())), "sd": dict(zip(F, sd.tolist()))}, f, indent=2)
                            note = f"kalibrasi selesai, disimpan ke {calib_path}"
                        else:
                            note = f"kalibrasi {len(raw_hist)}/{a.warm}"
                    else:
                        z_hist.append((raw - mu) / sd)
                        if role == "baseline" and n_ok <= a.warm + overlap:
                            note = f"pemanasan {n_ok}/{a.warm + overlap}"
                        else:
                            Z = np.array(z_hist)
                            vec = {}
                            for ci, f in enumerate(F):
                                vec[f] = Z[-1, ci]
                                for k in ctx:
                                    vec[f"{f}_m{k}"] = Z[-k:, ci].mean()    # rata-rata kausal, per sesi
                            x = np.array([[vec[f] for f in feats]])
                            pred = int(M["model"].predict(x)[0])
                            skor = float(M["model"].decision_function(x)[0])
                            contrib = None
                            if parts is not None:
                                contrib = explain(parts, x, feats)
                                bb = by_base(contrib)
                                top = sorted(bb.items(), key=lambda kv: -abs(kv[1]))[:3]
                                note += " | " + ", ".join(f"{k}{v:+.2f}" for k, v in top)
                            note = f"skor {skor:+.2f} -> {'STRES' if pred else 'tenang'} (blok: {name})" + note
                    slow = "  <- LEBIH LAMBAT dari langkah jendela!" if dt_c > a.step / speed else ""
                    print(f"[{n_ok}] T={T:.0f}s | mean_ibi {raw[0]:.0f} ms | {note} | hitung {dt_c:.1f} s{slow}",
                          flush=True)
                    results.append({"session": base, "block": name, "label": label, "t": w, "emit_t": T,
                                    **dict(zip(F, raw.tolist())), "skor": skor, "pred": pred, **({f"c_{k}": v for k, v in contrib.items()} if contrib else {}), "compute_s": dt_c, "buf_s": (float(t_fit[n - 1] - t_fit[i0]) if n > i0 else None), "splice_ms": shift_ms})
            if idle and not progressed:
                break
            if not progressed:
                time.sleep(a.poll / speed)
    except KeyboardInterrupt:
        print("\nberhenti oleh pengguna")
        raise
    finally:
        _write_qc(qc_log, folder, base)
        _summary(results, base, folder, a)
    return results


def _write_qc(qc_log, folder, base):
    if qc_log:
        import pandas as pd
        pd.DataFrame(qc_log).to_csv(os.path.join(folder, f"live_qc_{base}.csv"), index=False)
        bad = sum(1 for r in qc_log if not r["qc_ok"])
        print(f"QC: {bad} dari {len(qc_log)} jendela gagal (log: live_qc_{base}.csv)", flush=True)


def _summary(results, base, folder, a, out=None):
    if results:
        import pandas as pd
        out = out or a.out or os.path.join(folder, f"live_predictions{'_qc' if a.qc else ''}.csv")
        R = pd.DataFrame(results)
        R.to_csv(out, index=False)
        P = R.dropna(subset=["pred"])
        print(f"\ntersimpan: {out} | prediksi: {len(P)} jendela")
        if len(P) and P["label"].nunique() == 2:
            from sklearn.metrics import balanced_accuracy_score, roc_auc_score
            print("BA %.3f | AUC %.3f" % (balanced_accuracy_score(P["label"], P["pred"].astype(int)),
                                          roc_auc_score(P["label"], P["skor"])))
        cc = [c for c in P.columns if c.startswith("c_")]
        if len(P) and cc:
            base_of = {c: next(f for f in F if c[2:] == f or c[2:].startswith(f + "_m")) for c in cc}
            B = P[cc].T.groupby(base_of).sum().T          # kontribusi per fitur dasar
            imp = B.abs().mean(); imp = imp / imp.sum()
            print("\nXAI (kontribusi rata-rata per fitur dasar):")
            for f in F:
                line = f"  {f:10s} |kontribusi| {imp[f]:.2f}"
                for lb, nm in ((0, "tenang"), (1, "stres")):
                    s = B[f][P["label"] == lb]
                    if len(s):
                        line += f" | blok {nm}: {s.mean():+.2f}"
                print(line)
        if len(P):
            print("waktu hitung per jendela: rata-rata %.1f s, maks %.1f s" % (R["compute_s"].mean(), R["compute_s"].max()))
    else:
        print("tidak ada jendela yang dihitung")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session", nargs="?", help="folder sesi (lewati jika memakai --watch)")
    ap.add_argument("--watch", default=None, help="folder peserta (mis. data/P06): tunggu sesi baseline lalu kuis")
    ap.add_argument("--replay", default=None, help="folder peserta (mis. data/P04): proses sesi baseline lalu kuis yang SUDAH ada, lalu cetak BA/AUC gabungan")
    ap.add_argument("--speed", type=float, default=1.0,
                    help="untuk --replay: 0 = langsung semua (seperti dulu), 1 = real time, 10 = 10x lebih cepat")
    ap.add_argument("--visible-lag", type=float, default=0.0,
                    help="untuk --replay --speed>0: baris baru baru terlihat pembaca N detik (jam rekaman) setelah host_t-nya, "
                         "meniru latensi tulis perekam (default 0)")
    ap.add_argument("--only", choices=["both", "baseline", "kuis"], default="both", help="untuk --watch")
    ap.add_argument("--model", default="model_LogReg_180s.joblib")
    ap.add_argument("--role", choices=["auto", "baseline", "kuis"], default="auto")
    ap.add_argument("--calib", default=None, help="file kalibrasi (default: calib_live.json di folder peserta)")
    ap.add_argument("--norm", choices=["calib-s", "calib", "calib-mad"], default="calib-s")
    ap.add_argument("--warm", type=int, default=20)
    ap.add_argument("--nonoverlap", action="store_true",
                    help="hitung SD/MAD hanya dari jendela acuan yang tidak tumpang tindih")
    ap.add_argument("--win", type=int, default=180)
    ap.add_argument("--step", type=int, default=30)
    ap.add_argument("--lag", type=float, default=0.0)
    ap.add_argument("--buf", type=float, default=240.0,
                    help="panjang buffer geser untuk radar_beats (detik, dihitung mundur dari T); 0 = seluruh data sejak awal sesi (perilaku lama)")
    ap.add_argument("--min-beats", type=float, default=0.5)
    ap.add_argument("--poll", type=float, default=3.0, help="selang cek data baru (detik)")
    ap.add_argument("--idle", type=float, default=30.0, help="sesi dianggap selesai jika tidak ada data baru selama ini (detik)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--qc", action="store_true", help="lewati jendela yang gagal qc_radar.py (kalibrasi hanya dari jendela lolos)")
    a = ap.parse_args()
    if a.visible_lag and not (a.replay and a.speed > 0):
        print("peringatan: --visible-lag hanya berlaku bersama --replay --speed > 0; diabaikan", flush=True)
    if a.buf and a.buf < a.win + a.lag + 10.0:
        raise SystemExit(f"--buf {a.buf:g} terlalu pendek: minimal --win + --lag + 10 = {a.win + a.lag + 10.0:g} s (atau 0 untuk seluruh data)")
    sfx = "_qc" if a.qc else ""          # file kalibrasi dan prediksi dipisah supaya tidak menimpa hasil tanpa QC
    if not a.watch and not a.session and not a.replay:
        raise SystemExit("beri folder sesi, atau pakai --watch / --replay data/<peserta>")

    M = joblib.load(a.model)
    try:
        if a.replay:
            if a.speed <= 0:
                a.idle = min(a.idle, 1.0)                # folder sudah selesai: tidak perlu menunggu data baru
            pdir = os.path.normpath(a.replay)
            calib = a.calib or os.path.join(os.path.abspath(pdir), f"calib_live{sfx}.json")
            allres = []
            for role in ["baseline", "kuis"]:
                cands = [os.path.join(pdir, d) for d in os.listdir(pdir)
                         if "S2_" + role in d and os.path.isdir(os.path.join(pdir, d))]
                if not cands:
                    raise SystemExit(f"tidak ada folder sesi 'S2_{role}' di {pdir}")
                folder = max(cands)                      # nama memuat stempel waktu -> yang terbaru
                print(f"\nsesi {role}: {folder}", flush=True)
                allres += run_one(folder, role, a, M, calib)
            print("\n=== GABUNGAN baseline + kuis ===")
            _summary(allres, "gabungan", pdir, a, out=os.path.join(pdir, f"live_predictions_gabungan{sfx}.csv"))
        elif a.watch:
            since = time.time() - 5.0
            watch = os.path.normpath(a.watch)
            calib = a.calib or os.path.join(os.path.abspath(watch), f"calib_live{sfx}.json")
            allres = []
            for role in (["baseline", "kuis"] if a.only == "both" else [a.only]):
                folder = wait_for_session(watch, "S2_" + role, since)
                print(f"\nsesi {role} ditemukan: {folder}", flush=True)
                allres += run_one(folder, role, a, M, calib)
            print("\nsemua sesi selesai")
            if a.only == "both":
                print("\n=== GABUNGAN baseline + kuis ===")
                _summary(allres, "gabungan", watch, a, out=os.path.join(watch, f"live_predictions_gabungan{sfx}.csv"))
        else:
            folder = os.path.normpath(a.session)
            base = os.path.basename(folder)
            role = a.role
            if role == "auto":
                role = "baseline" if "baseline" in base else "kuis" if "kuis" in base else None
                if role is None:
                    raise SystemExit("tidak bisa menebak peran sesi dari nama folder; pakai --role baseline|kuis")
            calib = a.calib or os.path.join(os.path.dirname(os.path.abspath(folder)), f"calib_live{sfx}.json")
            run_one(folder, role, a, M, calib)
    except KeyboardInterrupt:
        print("\nberhenti oleh pengguna")


if __name__ == "__main__":
    main()
