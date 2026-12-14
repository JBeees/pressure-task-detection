#!/usr/bin/env python3
"""Item A-G dalam satu skrip (R1=P04, R2=P06, R3=P07, R4=P08, R5=P09).

Taruh di folder radar-h10-study (sejajar live_radar.py), lalu jalankan:

    uv run analisis_AFG.py --replay-args "--speed 1 --lag 0"   # A-F lalu G
    uv run analisis_AFG.py --skip-g                            # hanya A-F
    uv run analisis_AFG.py --skip-ef --skip-g                  # hanya A-D (tanpa radar_raw.csv)
    uv run analisis_AFG.py --only-g                            # hanya G
    uv run analisis_AFG.py --only-g --no-run                   # G: hanya hitung dari data/P0X_3f yang ada

Folder replay 6 fitur (data/P0X_replay) hanya DIBACA untuk A-F dan disalin untuk G;
tidak pernah ditimpa. Jika data/P0X_replay tidak ada, dipakai data/P0X.

A-F membaca dari data/P0X_replay:
    live_predictions_gabungan.csv, calib_live.json, live_qc_*S2_baseline*/kuis*.csv,
    folder sesi P0X_S2_baseline_* dan P0X_S2_kuis_* (radar_raw.csv, untuk E dan F);
    B membaca processed_wesad/features_180s.csv.
G: menyalin data/P0X_replay ke data/P0X_3f (tanpa keluaran lama), menjalankan
    live_radar.py --replay data/P0X_3f --model <model 3 fitur> <--replay-args>
    di salinan itu, lalu menghitung BA/sensitivitas/spesifisitas/AUC.

Fase: kalibrasi = jendela baca 1-20, pemanasan = 21-25 (tanpa prediksi),
baca-akhir = 26-35, kuis = 13 jendela terakhir. Label 1 (kuis) = positif.
Keluaran: dicetak sebagai tabel markdown dan disimpan ke hasil_AFG.md.
"""
import argparse
import glob
import json
import math
import os
import shlex
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy.signal import detrend, welch

HERE = os.path.dirname(os.path.abspath(__file__))
F3 = ["mean_ibi", "ibi_slope", "rsa_lnhf"]
N_WARM, N_PRED_FROM, WIN = 20, 26, 180
NA = "tidak tersedia"
SUBJ = {"R1": "P04", "R2": "P06", "R3": "P07", "R4": "P08", "R5": "P09"}


# ---------------------------------------------------------------- util
def fmt(v):
    if isinstance(v, (float, np.floating)):
        return NA if not np.isfinite(v) else f"{round(float(v), 3) + 0.0:.3f}"
    return str(v)


def md(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(fmt(v) for v in r) + " |")
    return "\n".join(out)


def pm(m, s):
    return f"{m:.3f} ± {s:.3f}"


def faseof(j):
    return "kalibrasi" if j <= N_WARM else ("pemanasan" if j < N_PRED_FROM else "prediksi")


def pick(folder, pattern):
    c = sorted(glob.glob(os.path.join(folder, "**", pattern), recursive=True))
    if not c:
        return None
    if len(c) > 1:
        print(f"  [peringatan] {len(c)} berkas cocok {pattern}; dipakai {os.path.relpath(c[-1], folder)}")
    return c[-1]


def src_folder(data_dir, s, src_suffix):
    f = os.path.join(data_dir, s + src_suffix)
    return f if os.path.isdir(f) else os.path.join(data_dir, s)


def load_subject(folder):
    d = pd.read_csv(os.path.join(folder, "live_predictions_gabungan.csv"))
    cj = json.load(open(os.path.join(folder, "calib_live.json")))
    ctx = [c for c in d.columns if c.endswith("_m10")]
    if not ctx:
        print("  [peringatan] tidak ada kolom *_m10: folder ini mungkin hasil model 3 fitur, bukan 6 fitur")
    mu = np.array([cj["mu"][f] for f in F3])
    sd = np.array([cj["sd"][f] for f in F3])
    b = d[d.block == "baca"].reset_index(drop=True)
    k = d[d.block != "baca"].reset_index(drop=True)
    if len(b) != 35 or len(k) != 13:
        print(f"  [peringatan] jumlah jendela baca/kuis = {len(b)}/{len(k)} (harapan 35/13)")
    for fr in (b, k):
        z = (fr[F3].values - mu) / sd
        for i, f in enumerate(F3):
            fr["z_" + f] = z[:, i]
        fr["hr"] = 60000.0 / fr["mean_ibi"]
    return {"d": d, "b": b, "k": k, "dir": folder}


# ---------------------------------------------------------------- A, D
def item_A(S):
    rows = []
    for s, v in S.items():
        b, k = v["b"], v["k"]
        for n, p in (("kalibrasi (1-20)", b.iloc[:N_WARM]), ("baca-akhir (26-35)", b.iloc[N_PRED_FROM - 1:35]),
                     (f"kuis ({len(k)})", k)):
            r = {"subjek": s, "fase": n, "n": len(p)}
            for f in F3 + ["hr"]:
                r[f] = pm(p[f].mean(), p[f].std(ddof=1))
            for f in F3:
                r["z_" + f] = p["z_" + f].mean()
            rows.append(r)
    return pd.DataFrame(rows).rename(columns={"mean_ibi": "mean_ibi (ms)", "ibi_slope": "ibi_slope (ms/s)",
                                              "hr": "HR (bpm)"})


def item_D(S):
    rows, sl = [], []
    for s, v in S.items():
        series = list(v["b"]["mean_ibi"]) + list(v["k"]["mean_ibi"])
        rows.append({"subjek": s, "deret mean_ibi (ms), baca lalu kuis": ", ".join(f"{x:.3f}" for x in series)})
        w = v["b"].iloc[N_WARM:35]
        sl.append({"subjek": s,
                   "kemiringan baca 21-35 (ms/jendela)": np.polyfit(np.arange(N_WARM + 1, 36), w.mean_ibi.values, 1)[0],
                   "kemiringan baca 21-35 (ms/menit)": np.polyfit(w.t.values, w.mean_ibi.values, 1)[0] * 60})
    return pd.DataFrame(rows), pd.DataFrame(sl)


# ---------------------------------------------------------------- B
def item_B(path, S):
    w = pd.read_csv(path)
    b1 = w.groupby("label")[F3].mean().reset_index()
    b1["label"] = b1["label"].astype(int)
    sd = w.sort_values(["subject", "t"]).groupby("subject").head(N_WARM).groupby("subject")[F3].std(ddof=1)
    b2 = pd.DataFrame([{"fitur": f, "rata-rata": sd[f].mean(), "minimum": sd[f].min(),
                        "min_subjek": f"S{sd[f].idxmin()}", "maksimum": sd[f].max(),
                        "maks_subjek": f"S{sd[f].idxmax()}"} for f in F3])
    mean_sd = sd.mean()
    b3 = pd.DataFrame([{"subjek": s, **{f: v["b"].iloc[:N_WARM][f].std(ddof=1) / mean_sd[f] for f in F3}}
                       for s, v in S.items()])
    return b1, b2, b3, w["subject"].nunique(), len(w)


# ---------------------------------------------------------------- C
def item_C(S):
    rows = []
    for s, v in S.items():
        fb, fk = pick(v["dir"], "live_qc_*S2_baseline*.csv"), pick(v["dir"], "live_qc_*S2_kuis*.csv")
        if not fb or not fk:
            rows.append({"subjek": s, "fase": "semua", "n": 0, "keterangan": f"{NA}: berkas live_qc tidak ditemukan"})
            continue
        q = pd.concat([pd.read_csv(fb), pd.read_csv(fk)], ignore_index=True)
        d = v["d"]
        if len(q) != len(d) or not np.allclose(q.t.values, d.t.values):
            rows.append({"subjek": s, "fase": "semua", "n": 0,
                         "keterangan": f"{NA}: baris live_qc tidak sejajar dengan berkas prediksi"})
            continue
        for n, sl in (("baca-akhir", slice(25, 35)), ("kuis", slice(35, 48))):
            a, bb = q.iloc[sl], d.iloc[sl]
            vit, raw = a.qc_hr_track.mean(), 60000.0 / bb.mean_ibi.mean()
            rows.append({"subjek": s, "fase": n, "n": len(a), "Viterbi (bpm)": vit,
                         "60000/mean_ibi (bpm)": raw, "selisih (bpm)": vit - raw,
                         "jendela gagal QC": int((~a.qc_ok.astype(bool)).sum()), "keterangan": ""})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- E, F
def session_dir(folder, role):
    c = [os.path.join(folder, x) for x in os.listdir(folder)
         if f"S2_{role}" in x and os.path.isdir(os.path.join(folder, x))]
    if not c:
        raise FileNotFoundError(f"folder sesi S2_{role} tidak ada di {folder}")
    return max(c)


def proxies(tg, ph, a, b, fs, dsp):
    m = (tg >= a) & (tg < b)
    rms, br, rat = [], [], []
    for x in ph.values():
        s = detrend(x[m], type="linear")                  # buang DC dan tren
        rms.append(np.sqrt(np.mean(s ** 2)))
        y = dsp.bandpass(s, fs, (0.1, 0.6), order=2)
        br.append(np.sqrt(np.mean(y ** 2)))               # amplitudo napas = RMS pita 0,1-0,6 Hz
        f, p = welch(s, fs=fs, nperseg=min(len(s), int(40 * fs)), nfft=4096)
        rat.append(p[(f >= 0.8) & (f <= 3.5)].sum() / p[f > 0].sum())
    return np.mean(rms), np.mean(br), 100 * np.mean(rat)


def item_EF(S, gap_s):
    sys.path.insert(0, HERE)
    sys.path.insert(0, os.path.join(HERE, "lib"))
    import studylib as SL
    from sigcorr import collection_hrv as CH
    from hrv import dsp
    from hrv.session import session_start

    FS = SL.COLLECTION_FS
    E, F1, F2, FN = [], [], [], []
    for s, v in S.items():
        b, k = v["b"], v["k"]
        for role, fase, a0, a1 in (("baseline", "baca-akhir", b.t.iloc[N_PRED_FROM - 1], b.t.iloc[34]),
                                   ("kuis", "kuis", k.t.iloc[0], k.t.iloc[-1])):
            try:
                folder = session_dir(v["dir"], role)
                t, A, C = SL.load_tiles(folder, session_start(folder))
                tg, ph = CH.phases(t, A, C, FS)
                r, br, rat = proxies(tg, ph, a0, a1 + WIN, FS, dsp)
                E.append({"subjek": s, "fase": fase, "awal (s)": a0, "akhir (s)": a1 + WIN,
                          "RMS fase total": r, "amplitudo napas (RMS 0,1-0,6 Hz)": br,
                          "rasio daya 0,8-3,5 Hz (%)": rat})
                if role != "baseline":
                    continue
                gaps = [(float(t[i]), float(t[i + 1])) for i in np.where(np.diff(t) > gap_s)[0]]
                empty = sorted({q for gs, ge in gaps for q in range(math.floor(gs) + 1, math.floor(ge))})
                FN.append({"subjek": s, f"celah > {gap_s} s": len(gaps),
                           "total panjang celah (s)": sum(g1 - g0 for g0, g1 in gaps),
                           "detik kosong utuh": len(empty)})
                aff = set()
                for q in empty:
                    js = [j + 1 for j, w in enumerate(b.t.values) if w <= q and q + 1 <= w + WIN]
                    aff.update(js)
                    F1.append({"subjek": s, "detik sesi": q, "jendela baca": str(js),
                               "fase": ", ".join(sorted({faseof(j) for j in js})) or NA})
                if not empty:
                    F1.append({"subjek": s, "detik sesi": NA, "jendela baca": NA,
                               "fase": "tidak ada detik kosong utuh pada definisi ini"})
                if aff:
                    Z = pd.DataFrame(b[["z_" + f for f in F3]].values, columns=F3, index=range(1, len(b) + 1))
                    oth = Z.drop(index=sorted(aff))
                    med = oth.median()
                    F2.append({"subjek": s, "jendela": f"median {len(oth)} jendela lain", "fase": "-",
                               **{"z " + f: med[f] for f in F3}, **{"selisih " + f: np.nan for f in F3}})
                    for j in sorted(aff):
                        F2.append({"subjek": s, "jendela": j, "fase": faseof(j),
                                   **{"z " + f: Z.loc[j, f] for f in F3},
                                   **{"selisih " + f: Z.loc[j, f] - med[f] for f in F3}})
            except Exception as e:  # noqa: BLE001
                E.append({"subjek": s, "fase": fase, "awal (s)": np.nan, "akhir (s)": np.nan,
                          "RMS fase total": np.nan, "amplitudo napas (RMS 0,1-0,6 Hz)": np.nan,
                          "rasio daya 0,8-3,5 Hz (%)": f"{NA}: {e}"})
                print(f"  [E/F] {s} {role}: GAGAL {e}")
    return pd.DataFrame(E), pd.DataFrame(FN), pd.DataFrame(F1), pd.DataFrame(F2)


# ---------------------------------------------------------------- G
def ignore_outputs(_d, names):
    return [n for n in names if n.startswith(("live_predictions", "live_qc_", "calib_live"))]


def prepare(src, dst, link, force):
    if os.path.exists(dst):
        if not force:
            print(f"  {dst} sudah ada, dipakai ulang (keluaran lama akan ditimpa; --force untuk salin ulang)")
            return
        shutil.rmtree(dst)

    def cp(a, b, *, follow_symlinks=True):
        if link:
            try:
                os.link(a, b)
                return b
            except OSError:
                pass
        return shutil.copy2(a, b)

    shutil.copytree(src, dst, ignore=ignore_outputs, copy_function=cp)
    print(f"  disalin {src} -> {dst}")


def run_replay(folder, model, extra):
    cmd = [sys.executable, os.path.join(HERE, "live_radar.py"), "--replay", folder, "--model", model] + extra
    print("  $", " ".join(shlex.quote(c) for c in cmd))
    with open(os.path.join(folder, "replay_log.txt"), "w") as log:
        r = subprocess.run(cmd, cwd=HERE, stdout=log, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise RuntimeError(f"live_radar.py berhenti dengan kode {r.returncode} (lihat {folder}/replay_log.txt)")


def evaluate(folder):
    from sklearn.metrics import roc_auc_score
    path = os.path.join(folder, "live_predictions_gabungan.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} tidak ada")
    d = pd.read_csv(path)
    ctx = [c for c in d.columns if c.endswith("_m10")]
    if ctx:
        raise ValueError(f"kolom konteks {ctx} ada: ini hasil model 6 fitur, bukan 3 fitur")
    P = d.dropna(subset=["pred"])
    y, p = P.label.astype(int).values, P.pred.astype(int).values
    n0, n1 = int((y == 0).sum()), int((y == 1).sum())
    tp, tn = int(((p == 1) & (y == 1)).sum()), int(((p == 0) & (y == 0)).sum())
    se = tp / n1 if n1 else np.nan
    sp = tn / n0 if n0 else np.nan
    auc = roc_auc_score(y, P.skor.values) if n0 and n1 else np.nan
    return {"BA": np.nanmean([se, sp]), "sensitivitas": se, "spesifisitas": sp, "AUC": auc,
            f"TP / {n1}": tp, f"TN / {n0}": tn, "n jendela": len(P)}


def item_G(a):
    model = os.path.abspath(a.model)
    if not a.no_run:
        if not os.path.exists(model):
            return f"{NA}: model tidak ditemukan: {model}"
        import joblib
        feats = joblib.load(model).get("feats")
        if feats != F3:
            return f"{NA}: model ini bukan 3 fitur dasar (feats = {feats}); latih dengan --ctx \"\"."
        print(f"[model] {model} feats = {feats}")
    rows = []
    for r, s in SUBJ.items():
        folder = os.path.join(a.data_dir, s + a.suffix)
        print(f"[G {r} = {s}]")
        try:
            if not a.no_run:
                src = src_folder(a.data_dir, s, a.src_suffix)
                if os.path.abspath(src) == os.path.abspath(folder):
                    raise ValueError("folder sumber sama dengan folder keluaran")
                prepare(src, folder, a.link, a.force)
                run_replay(folder, model, shlex.split(a.replay_args))
            rows.append({"subjek": f"{s} ({r})", **evaluate(folder)})
        except Exception as e:  # noqa: BLE001
            print(f"  GAGAL: {e}")
            rows.append({"subjek": f"{s} ({r})", "BA": NA, "sensitivitas": NA, "spesifisitas": NA, "AUC": NA,
                         "TP / 13": NA, "TN / 10": NA, "n jendela": f"{NA}: {e}"})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--src-suffix", default="_S1", help="folder replay 6 fitur: data/P0X<suffix> (jika tidak ada: data/P0X)")
    ap.add_argument("--wesad", default="features_180s.csv")
    ap.add_argument("--gap", type=float, default=0.5, help="ambang celah antar pasangan tile (s) yang dicatat (F)")
    ap.add_argument("--skip-ef", action="store_true", help="lewati E dan F (butuh radar_raw.csv)")
    ap.add_argument("--skip-g", action="store_true", help="lewati G")
    ap.add_argument("--only-g", action="store_true", help="hanya G")
    ap.add_argument("--model", default="model_LogReg_180s_3f.joblib", help="model 3 fitur untuk G")
    ap.add_argument("--replay-args", default="--lag 0 --speed 1", help="argumen tambahan live_radar.py untuk G, samakan dengan replay 6 fitur")
    ap.add_argument("--suffix", default="_3f", help="akhiran folder keluaran G: data/P0X<suffix>")
    ap.add_argument("--link", action="store_true", help="G: hard link berkas masukan, bukan salin")
    ap.add_argument("--force", action="store_true", help="G: hapus dan salin ulang data/P0X_3f bila sudah ada")
    ap.add_argument("--no-run", action="store_true", help="G: lewati salin dan replay, hanya hitung metrik")
    ap.add_argument("--out", default="hasil_AFG.md")
    a = ap.parse_args()

    out = []

    def sec(title, *tables, note=None):
        out.append(f"## {title}\n")
        if note:
            out.append(note + "\n")
        for t in tables:
            out.append((md(t) if isinstance(t, pd.DataFrame) else str(t)) + "\n")

    if not a.only_g:
        S = {}
        for s in SUBJ.values():
            folder = src_folder(a.data_dir, s, a.src_suffix)
            print(f"[muat] {s} dari {folder}")
            S[s] = load_subject(folder)
        sec("A. Nilai mentah per subjek dan fase", item_A(S),
            note="Rata-rata ± SD (ddof=1). HR = 60000/mean_ibi per jendela. z = skor-z setelah kalibrasi (rata-rata per fase).")
        if os.path.exists(a.wesad):
            b1, b2, b3, ns, nw = item_B(a.wesad, S)
            sec("B. Pembanding WESAD", note=f"{ns} subjek, {nw} jendela, fitur mentah.")
            sec("B1. Rata-rata per label (0 = tidak stres, 1 = stres)", b1)
            sec("B2. SD pada 20 jendela pertama tiap subjek, agregat antarsubjek", b2)
            sec("B3. Rasio SD kalibrasi radar / rata-rata SD kalibrasi WESAD", b3)
        else:
            sec("B. Pembanding WESAD", note=f"{NA}: {a.wesad} tidak ditemukan.")
        sec("C. Laju Viterbi vs 60000/mean_ibi mentah", item_C(S),
            note="Viterbi = rata-rata qc_hr_track per fase (rata-rata per jendela, bukan jejak per detik). "
                 "Selisih = Viterbi - mentah. Jendela gagal QC tetap dihitung.")
        dd, ds = item_D(S)
        sec("D. Deret mean_ibi mentah (ms)", dd, ds)
        if not a.skip_ef:
            E, FN, F1, F2 = item_EF(S, a.gap)
            sec("E. Proksi gerakan dari data mentah radar", E,
                note="PROKSI, bukan ukuran gerakan tervalidasi. Rata-rata atas 16 sinyal fase; RMS setelah detrend linear; "
                     "rentang waktu = awal jendela pertama sampai akhir jendela terakhir fase itu (jam sesi).")
            sec("F. Detik tanpa pasangan frame, sesi baca", FN, F1, F2,
                note="Detik kosong = bin [k, k+1) s pada jam sesi tanpa satu pun pasangan tile. "
                     "Jendela dihitung memuat detik itu bila w <= k dan k+1 <= w+180. "
                     "Median pembanding = jendela baca lain subjek yang sama (di luar jendela terdampak).")
        else:
            sec("E dan F", note="Dilewati (--skip-ef).")
    if not a.skip_g or a.only_g:
        g = item_G(a)
        sec("G. LogReg 3 fitur dasar (--ctx \"\"), replay ke radar", g,
            note="Label 1 (kuis) = positif. Jendela: baca 26-35 (label 0) dan kuis (label 1).")
    text = "\n".join(out)
    print("\n" + text)
    with open(a.out, "w") as f:
        f.write(text)
    print(f"\nTersimpan di {a.out}")


if __name__ == "__main__":
    main()
