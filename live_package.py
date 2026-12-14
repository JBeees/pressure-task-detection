#!/usr/bin/env python3
"""live_package.py - paket hasil Subbab 5.2 (R1-R5 = P04, P06, P07, P08, P09), tanpa QC (--qc tidak dipakai).

Taruh di folder radar-h10-study (sejajar live_radar.py), lalu:
    uv run live_package.py                      # semua bagian
    uv run live_package.py --skip-raw           # lewati Bagian E (baca radar_raw.csv) bila ingin cepat

Menulis: paket_R1R5.md, R1R5_C_jendela.csv, R1R5_C_jendela_penuh.csv, R1R5_D_dinamika.csv
Semua angka dihitung dari berkas; yang tidak ada sumbernya ditulis TIDAK ADA.
"""
import argparse, glob, hashlib, json, os, platform, subprocess, sys, datetime as dt
import numpy as np, pandas as pd
import joblib
from sklearn.metrics import f1_score, roc_auc_score

F = ["mean_ibi", "ibi_slope", "rsa_lnhf"]
NA = "TIDAK ADA"
DEV = []          # daftar akhir TIDAK ADA / DEVIASI
GAPS = []         # jeda antar tes hitung (s)
OUT = []          # baris markdown


def dev(s):
    if s not in DEV:
        DEV.append(s)


def fm(v, nd=3):
    if v is None:
        return NA
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (float, np.floating)):
        return "NaN" if not np.isfinite(v) else f"{v:.{nd}f}"
    return str(v)


def table(rows, cols=None, title=None, src=None):
    if title:
        OUT.append(f"\n**{title}**\n")
    if not rows:
        OUT.append("(kosong)\n")
        return
    cols = cols or list(rows[0].keys())
    OUT.append("| " + " | ".join(cols) + " |")
    OUT.append("|" + "|".join(["---"] * len(cols)) + "|")
    for r in rows:
        OUT.append("| " + " | ".join(fm(r.get(c)) for c in cols) + " |")
    if src:
        OUT.append(f"\nSumber: {src}\n")
    else:
        OUT.append("")


def head(s):
    OUT.append(f"\n## {s}\n")


def md5(p):
    try:
        return hashlib.md5(open(p, "rb").read()).hexdigest()
    except OSError:
        return None


def mm(x):
    """(mean, sd populasi, sd sampel)"""
    x = np.asarray([v for v in x if np.isfinite(v)], float)
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    return x.mean(), x.std(), (x.std(ddof=1) if len(x) > 1 else np.nan)


def conf(y, p):
    y, p = np.asarray(y).astype(int), np.asarray(p).astype(int)
    return (int(((y == 1) & (p == 1)).sum()), int(((y == 0) & (p == 1)).sum()),
            int(((y == 1) & (p == 0)).sum()), int(((y == 0) & (p == 0)).sum()))


def metrics(y, p):
    tp, fp, fn, tn = conf(y, p)
    sens = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    ba = np.nanmean([sens, spec]) if not (np.isnan(sens) and np.isnan(spec)) else np.nan
    f1m = f1_score(y, p, average="macro", labels=[0, 1], zero_division=0)
    return dict(TP=tp, FP=fp, FN=fn, TN=tn, sens=sens, spec=spec, BA=ba, F1m=f1m,
                pred_stres_label0=(fp / (fp + tn) if fp + tn else np.nan),
                pred_stres_label1=(tp / (tp + fn) if tp + fn else np.nan))


def read_events(path):
    e = pd.read_csv(path)
    e.columns = [c.strip() for c in e.columns]
    e["value"] = e["value"].astype(str).str.strip()
    return e


def blocks(e):
    st, out = {}, {}
    for _, r in e.iterrows():
        if r["kind"] == "block_start":
            st[r["value"]] = float(r["host_t"])
        elif r["kind"] == "block_end" and r["value"] in st:
            out[r["value"]] = (st.pop(r["value"]), float(r["host_t"]))
    return out


STRESS = ("kurang7", "campur", "kurang13", "kurang17", "stres")


def expected(b0, b1, win, step):
    w, k, out = 0.0, 0, []
    while w + win <= (b1 - b0) + 1.0:
        out.append((k, w))
        w += step
        k += 1
    return out


def module_dist(d):
    """Jarak target yang dilaporkan modul radar (radar_vitals.csv, kind=DI, kolom v2, nilai > 0)."""
    p = os.path.join(d, "radar_vitals.csv")
    if not os.path.exists(p):
        return None
    v = pd.read_csv(p)
    v.columns = [c.strip() for c in v.columns]
    sel = v["kind"].astype(str).str.strip() == "DI"
    x = pd.to_numeric(v.loc[sel, "v2"], errors="coerce")
    x = x[x > 0]
    if not len(x):
        return None
    return dict(n=int(len(x)), median=float(x.median()), p5=float(np.percentile(x, 5)), p95=float(np.percentile(x, 95)), min=float(x.min()), max=float(x.max()))


def one_session_dir(pdir, key):
    c = sorted(d for d in glob.glob(os.path.join(pdir, f"*S2_{key}_*")) if os.path.isdir(d))
    if len(c) != 1:
        dev(f"{pdir}: ditemukan {len(c)} folder sesi {key} (dipakai: {c[0] if c else 'tidak ada'})")
    return c[0] if c else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--model", default="model_LogReg_180s.joblib")
    ap.add_argument("--map", default="R1=P04,R2=P06,R3=P07,R4=P08,R5=P09")
    ap.add_argument("--win", type=int, default=180)
    ap.add_argument("--step", type=int, default=30)
    ap.add_argument("--warm", type=int, default=20)
    ap.add_argument("--skip-raw", action="store_true")
    ap.add_argument("--speed", type=float, default=1.0, help="--speed yang dipakai pada live_radar.py --replay (bawaan 1.0 = real time; 0 = tanpa pacing). Dipakai untuk teks mode dan perkiraan waktu mulai di F3")
    ap.add_argument("--tinggi-meja-cm", default=None, help="isi manual, mis. 75")
    ap.add_argument("--posisi-sensor", default=None, help="isi manual, mis. 'tepat di atas meja'")
    ap.add_argument("--aplikasi-lain", default=None, help="isi manual, mis. 'peramban Brave'")
    ap.add_argument("--out", default="paket_R1R5")
    a = ap.parse_args()
    MAP = dict(x.split("=") for x in a.map.split(","))
    root = os.getcwd()
    sys.path.insert(0, os.path.join(root, "lib"))
    sys.path.insert(0, root)

    M = joblib.load(a.model)
    pipe = M["model"]
    feats = M["feats"]
    steps = getattr(pipe, "steps", None)
    scaler = steps[0][1] if steps else None
    lr = steps[-1][1] if steps else pipe
    intercept = float(lr.intercept_[0])
    coef = lr.coef_[0]

    S = {}
    for R, P in MAP.items():
        pdir = os.path.join(a.data, P)
        g = pd.read_csv(os.path.join(pdir, "live_predictions_gabungan.csv"))
        cal = json.load(open(os.path.join(pdir, "calib_live.json")))
        bdir, kdir = one_session_dir(pdir, "baseline"), one_session_dir(pdir, "kuis")
        s = dict(R=R, P=P, pdir=pdir, g=g, cal=cal, bdir=bdir, kdir=kdir)
        for tag, d in (("b", bdir), ("k", kdir)):
            s[tag + "_meta"] = json.load(open(os.path.join(d, "meta.json")))
            s[tag + "_info"] = json.load(open(os.path.join(d, "session_info.json")))
            s[tag + "_ev"] = read_events(os.path.join(d, "events.csv"))
            s[tag + "_blk"] = blocks(s[tag + "_ev"])
            qcp = glob.glob(os.path.join(d, "live_qc_*.csv"))
            s[tag + "_qc"] = pd.read_csv(qcp[0]) if qcp else None
            s[tag + "_name"] = os.path.basename(d)
        S[R] = s

    OUT.append("# Paket hasil Subbab 5.2 - sesi R1-R5 (live_radar.py --replay --speed " + f"{a.speed:g}" + ", tanpa QC)")
    OUT.append(f"\nDibuat: {dt.datetime.now().isoformat(timespec='seconds')} | pemetaan: " + ", ".join(f"{r}={p}" for r, p in MAP.items()))
    OUT.append("\nMetrik: kelas stres (label 1) = positif; BA = rata-rata sensitivitas dan spesifisitas; F1-macro = rata-rata F1 kedua kelas; rata-rata antarsubjek +- SD populasi (np.std) dan SD sampel (ddof=1).\n")

    # ------------------------------------------------------------------ A
    head("BAGIAN A. Konfigurasi dan penyimpangan")
    rows = []
    for R, s in S.items():
        bm, km, bi, ki = s["b_meta"], s["k_meta"], s["b_info"], s["k_info"]
        rvs = s["b_ev"][s["b_ev"]["kind"] == "radar_version"]["value"].tolist()
        rows.append({"ID": R, "asli": s["P"], "tanggal_baseline": bm["start_wall"][:19], "tanggal_kuis": km["start_wall"][:19],
                     "jarak_dicatat_skrip_cm": bi.get("distance_cm"), "posisi": bi.get("posture"), "protokol": bi.get("protocol_version"),
                     "tinggi_meja_cm": a.tinggi_meja_cm or NA, "posisi_sensor": a.posisi_sensor or NA, "radar_version": rvs[0] if rvs else NA,
                     "polar": bi.get("polar")})
    table(rows, title="A1. Subjek dan konfigurasi fisik", src="<sesi>/meta.json (start_wall), session_info.json (distance_cm = argumen --distance-cm skrip perekam, bawaan 50.0; bukan hasil ukur per subjek kecuali diketik manual), events.csv (radar_version). Tinggi meja dan posisi sensor dari argumen --tinggi-meja-cm / --posisi-sensor (isi manual peneliti); bila kosong = TIDAK ADA.")
    if not a.tinggi_meja_cm:
        dev("Tinggi meja dan posisi sensor tidak tercatat di meta.json/session_info.json")
    dev("jarak_dicatat_skrip_cm = 50.0 pada semua sesi = nilai argumen --distance-cm (bawaan 50.0 di run_session.py/rec_stress.py); tidak bisa dibedakan dari berkas apakah diketik atau bawaan")
    mrows = []
    for R, s in S.items():
        for tag, nm in (("b", "baseline"), ("k", "kuis")):
            md_ = module_dist(s[tag + "dir"])
            mrows.append({"ID": R, "sesi": nm, "n_sampel_DI": md_["n"] if md_ else None, "median_cm": md_["median"] if md_ else None,
                          "p5_cm": md_["p5"] if md_ else None, "p95_cm": md_["p95"] if md_ else None, "min_cm": md_["min"] if md_ else None, "maks_cm": md_["max"] if md_ else None})
    table(mrows, title="A1b. Jarak target yang dilaporkan modul radar", src="<sesi>/radar_vitals.csv, baris kind=DI, kolom v2 (cm), nilai > 0 (cara sama dengan lib/hrv/pipeline.py). Ini jarak yang diukur modul MR60BHA2 ke target terdeteksi, bukan penggaris.")
    rows = []
    for R, s in S.items():
        bb, kb = s["b_blk"], s["k_blk"]
        d = lambda blk, n: (blk[n][1] - blk[n][0]) if n in blk else None
        ks = [n for n in ("kurang13", "campur", "kurang17") if n in kb]
        order = " > ".join(sorted(ks, key=lambda n: kb[n][0]))
        gaps = [kb[y][0] - kb[x][1] for x, y in zip(sorted(ks, key=lambda n: kb[n][0]), sorted(ks, key=lambda n: kb[n][0])[1:])]
        GAPS.extend(gaps)
        rows.append({"ID": R, "urutan_baseline": " > ".join(sorted(bb, key=lambda n: bb[n][0])), "R_s": d(bb, "r"), "N_s": d(bb, "baca"), "jeda_s": d(bb, "jeda"),
                     "urutan_kuis": order, "S4a_s": d(kb, ks[0]) if ks else None, "S4b_s": d(kb, ks[1]) if len(ks) > 1 else None,
                     "S4c_s": d(kb, ks[2]) if len(ks) > 2 else None, "jeda_4a-4b_s": gaps[0] if gaps else None, "jeda_4b-4c_s": gaps[1] if len(gaps) > 1 else None,
                     "warmup_baseline_s": s["b_meta"].get("warmup_s"), "warmup_kuis_s": s["k_meta"].get("warmup_s"),
                     "rekam_baseline_s": s["b_meta"]["end_host_t"] - s["b_meta"]["start_host_t"], "rekam_kuis_s": s["k_meta"]["end_host_t"] - s["k_meta"]["start_host_t"]})
    table(rows, title="A2. Urutan dan durasi aktual fase", src="<sesi>/events.csv (block_start/block_end, host_t), meta.json (warmup_s, start_host_t, end_host_t). Durasi = selisih host_t.")
    ws = {s["b_meta"].get("warmup_s") for s in S.values()}
    rows = []
    for R, s in S.items():
        al = [os.path.exists(os.path.join(d, "alerts.csv")) for d in (s["bdir"], s["kdir"])]
        nb = lambda tag: int((s[tag + "_ev"]["kind"] == "block_start").sum())
        rows.append({"ID": R, "recorder_phase": f"{s['b_info'].get('recorder_phase')}/{s['k_info'].get('recorder_phase')}",
                     "error": f"{s['b_info'].get('error') or 'null'}/{s['k_info'].get('error') or 'null'}", "notes": ((s["b_info"].get("notes") or "") + " ; " + (s["k_info"].get("notes") or "")).strip(" ;") or "(kosong)",
                     "alerts.csv_ada": any(al), "block_start_baseline": nb("b"), "block_start_kuis": nb("k"),
                     "fase_terpotong_atau_diulang": "tidak ada penanda ganda/hilang" if nb("b") == 3 and nb("k") == 3 else "CEK", "gangguan_sensor": NA,
                     "restart_program": NA, "gerakan_besar": NA})
    table(rows, title="A3. Penyimpangan tercatat", src="session_info.json (recorder_phase, error, notes), keberadaan alerts.csv, jumlah block_start di events.csv. Gangguan sensor, restart, gerakan besar tidak tercatat di berkas.")
    dev("Gangguan sensor, restart program, dan gerakan besar subjek tidak tercatat di berkas (hanya error=null dan alerts.csv)")
    # program / parameter
    files = ["live_radar.py", "replay_radar.py", "analyze_radar.py", "qc_radar.py", "lib/studylib.py", "lib/sigcorr/radar_hrv.py",
             "lib/sigcorr/collection_hrv.py", "lib/hrv/session.py", "lib/hrv/dsp.py", a.model]
    rows = []
    for f in files:
        mt = None
        if os.path.exists(f):
            mt = dt.datetime.fromtimestamp(os.path.getmtime(f)).isoformat(timespec="seconds")
        rows.append({"berkas": f, "md5": md5(f) or NA, "diubah": mt or NA})
    table(rows, title="A4. Versi program (tidak ada git; md5 sebagai pengganti commit)", src="md5 dan mtime berkas saat paket dijalankan.")
    dev("Tidak ada commit git; versi program diidentifikasi dengan md5 berkas")
    # parameter terkunci
    par = []
    try:
        import studylib as SL
        from sigcorr import radar_hrv as RH
        import inspect
        from sigcorr import collection_hrv as CH
        cfg = RH.RadarHRVConfig(hr_band=(1.0, min(3.0, 0.45 * SL.COLLECTION_FS)))
        card = inspect.signature(CH.cardiac_band).parameters["band"].default
        par = [("COLLECTION_FS (pasang/s)", SL.COLLECTION_FS), ("NN_FRAC (studylib.nn_intervals)", SL.NN_FRAC),
               ("filter detak (collection_hrv.cardiac_band) Hz", card), ("pita Viterbi hr_band Hz", cfg.hr_band),
               ("track_win_s", cfg.track_win_s), ("track_hop_s", cfg.track_hop_s), ("track_sigma_bpm", cfg.track_sigma_bpm),
               ("whiten_hz", cfg.whiten_hz), ("harmonic_weight", cfg.harmonic_weight), ("mod_bw Hz", cfg.mod_bw),
               ("resp_band Hz", cfg.resp_band), ("resp_harmonics", cfg.resp_harmonics), ("resp_win_s", cfg.resp_win_s)]
        try:
            import qc_radar as QC
            par += [("QC_HR_TOL_MIN_BPM (tidak dipakai, tanpa --qc)", QC.QC_HR_TOL_MIN_BPM), ("QC_HR_TOL_FRAC (tidak dipakai)", QC.QC_HR_TOL_FRAC),
                    ("QC_MIN_VALID_FRAC (tidak dipakai)", QC.QC_MIN_VALID_FRAC)]
        except Exception as e:                                   # noqa: BLE001
            par.append(("qc_radar", f"gagal impor: {e}"))
    except Exception as e:                                       # noqa: BLE001
        par = [("impor studylib/sigcorr", f"gagal: {e}")]
        dev(f"Nilai parameter tidak bisa diimpor dari kode ({e}); isi dari kode sumber secara manual")
    par += [("lag (jeda) detik", "0 (argumen --lag 0 pada perintah replay; bawaan live_radar.py 0.0)"), ("jendela / langkah (s)", f"{a.win} / {a.step}"),
            ("jendela kalibrasi / pemanasan", f"{a.warm} / {max(a.win // a.step - 1, 0)}"), ("min IBI valid per detik", "0.5 (bawaan --min-beats)"),
            ("rentang IBI (studylib.nn_intervals)", "0.3 s < IBI < 2.0 s"), ("penyimpangan IBI", "> NN_FRAC terhadap median +-5 tetangga (radar_hrv.artifact_flags)"),
            ("denyut per siklus", "satu denyut tiap 2*pi fase terdemodulasi (radar_hrv.demod_beats), refine=False (studylib.radar_beats)"),
            ("normalisasi", "calib-s dari 20 jendela baca pertama; rata-rata kausal 10 jendela per sesi"), ("mode", f"live_radar.py --replay data/<peserta> --lag 0 --speed {a.speed:g} --model model_LogReg_180s.joblib, tanpa --qc"),
            ("--speed (replay)", f"{a.speed:g} (data radar_raw.csv dilepas bertahap mengikuti jam rekaman; 0 = tanpa pacing)"),
            ("--visible-lag (replay)", "0.0 (bawaan; baris baru terlihat pembaca tepat pada host_t-nya)")]
    table([{"parameter": k, "nilai": v} for k, v in par], title="A5. Parameter terkunci", src="lib/studylib.py, lib/sigcorr/radar_hrv.py, lib/sigcorr/collection_hrv.py, live_radar.py (argumen), log terminal.")
    mrows = [{"item": "berkas", "nilai": a.model}, {"item": "fitur (urutan)", "nilai": ", ".join(feats)}, {"item": "norm / win / params (dari berkas)", "nilai": f"{M.get('norm')} / {M.get('win')} / {M.get('params')}"},
             {"item": "estimator", "nilai": type(lr).__name__}, {"item": "C", "nilai": getattr(lr, "C", None)}, {"item": "class_weight", "nilai": getattr(lr, "class_weight", None)},
             {"item": "intercept", "nilai": intercept}]
    for f, c in zip(feats, coef):
        mrows.append({"item": f"coef {f}", "nilai": float(c)})
    if scaler is not None:
        for f, m_, sc in zip(feats, scaler.mean_, scaler.scale_):
            mrows.append({"item": f"scaler {f} (mean / scale)", "nilai": f"{m_:.3f} / {sc:.3f}"})
    table(mrows, title="A6. Model LogReg", src=f"{a.model} (joblib). Model dilatih pada WESAD (tidak dilatih pada data radar).")
    table([{"item": "angka berasal dari live sungguhan?", "jawaban": f"TIDAK (bukan --watch saat perekaman). Rekaman live sungguhan; seluruh prediksi dihasilkan live_radar.py --replay --speed {a.speed:g}: radar_raw.csv dan events.csv dilepas bertahap mengikuti jam rekaman, fit_clock dan penanda blok hanya melihat data yang sudah 'terjadi' (jalur sama dengan --watch). Peneliti memutuskan hasil ini setara dengan live; hasil --watch R1-R5 tidak tersimpan sebagai pembanding"},
           {"item": "mesin saat replay", "jawaban": f"{platform.processor() or 'x86_64'}; lscpu: " + (subprocess.run("lscpu | grep -E 'Model name|^CPU\\(s\\)'", shell=True, capture_output=True, text=True).stdout.replace("\n", "; ").strip() or NA)},
           {"item": "parameter dipilih/diubah memakai data R1-R5?", "jawaban": "ISI MANUAL oleh peneliti (lihat daftar di akhir); bukan dari berkas"}],
          title="A7. Asal angka", src="log terminal live4/6/7/8/9.txt, mtime keluaran, lscpu.")
    dev(f"Seluruh angka klasifikasi berasal dari live_radar.py --replay --speed {a.speed:g} (dilepas bertahap mengikuti jam rekaman), bukan --watch saat perekaman; tidak ada hasil --watch yang tersimpan")

    # ------------------------------------------------------------------ per subjek proses data
    mu_cache = {}
    ALLC = []
    for R, s in S.items():
        g, cal = s["g"].copy(), s["cal"]
        mu = np.array([cal["mu"][f] for f in F]); sd = np.array([cal["sd"][f] for f in F])
        g["sesi"] = np.where(g["session"] == s["b_name"], "baca", np.where(g["session"] == s["k_name"], "kuis", "?"))
        g["idx_sesi"] = g.groupby("session").cumcount() + 1
        Z = np.zeros((len(g), 3)); X = np.zeros((len(g), len(feats)))
        for sess in (s["b_name"], s["k_name"]):
            ix = np.flatnonzero((g["session"] == sess).to_numpy())
            z = (g.loc[ix, F].to_numpy() - mu) / sd
            m10 = np.array([z[max(0, i - 9):i + 1].mean(0) for i in range(len(z))])
            Z[ix] = z
            vec = {f: z[:, j] for j, f in enumerate(F)}
            vec.update({f + "_m10": m10[:, j] for j, f in enumerate(F)})
            X[ix] = np.column_stack([vec[f] for f in feats])
        g["mean_ibi_z"], g["ibi_slope_z"], g["rsa_lnhf_z"] = Z[:, 0], Z[:, 1], Z[:, 2]
        g["used"] = g["pred"].notna()
        used = g["used"].to_numpy()
        g["skor_rekon"] = np.nan
        g["pred_rekon"] = np.nan
        if used.any():
            g.loc[used, "skor_rekon"] = pipe.decision_function(X[used])
            g.loc[used, "pred_rekon"] = pipe.predict(X[used])
        b0 = s["b_blk"]["baca"][0] - s["b_meta"]["start_host_t"]
        sb = [n for n in s["k_blk"] if n in STRESS]
        k0 = min(s["k_blk"][n][0] for n in sb) - s["k_meta"]["start_host_t"]
        k1 = max(s["k_blk"][n][1] for n in sb) - s["k_meta"]["start_host_t"]
        b1 = s["b_blk"]["baca"][1] - s["b_meta"]["start_host_t"]
        s.update(b0=b0, b1=b1, k0=k0, k1=k1, g=g, mu=mu, sd=sd)
        g["menit"] = np.where(g["sesi"] == "baca", (g["emit_t"] - b0) / 60, (g["emit_t"] - k0) / 60)
        g["acuan"] = np.where(g["sesi"] == "baca", "N", "S")

    # ------------------------------------------------------------------ B
    head("BAGIAN B. Jendela per subjek dan label")
    rows, drop_rows, first_rows = [], [], []
    tot = dict(built=0, ref=0, v0=0, v1=0, u0=0, u1=0)
    for R, s in S.items():
        g = s["g"]
        eb = expected(s["b0"], s["b1"], a.win, a.step); ek = expected(s["k0"], s["k1"], a.win, a.step)
        gb, gk = g[g["sesi"] == "baca"], g[g["sesi"] == "kuis"]
        miss = []
        for lab, ex, gg, off in ((0, eb, gb, s["b0"]), (1, ek, gk, s["k0"])):
            have = gg["t"].to_numpy()
            for k, w in ex:
                if not (np.abs(have - (off + w)) < 0.05).any():
                    miss.append((lab, k, off + w))
        ref = int((gb["pred"].isna()).sum())
        v0, v1 = sum(1 for m in miss if m[0] == 0), sum(1 for m in miss if m[0] == 1)
        u0, u1 = int(((g["used"]) & (g["label"] == 0)).sum()), int(((g["used"]) & (g["label"] == 1)).sum())
        rows.append({"subjek": R, "terbentuk": len(eb) + len(ek), "dibuang_acuan": ref, "validasi_label0": v0, "validasi_label1": v1,
                     "dipakai_label0": u0, "dipakai_label1": u1, "total_dipakai": u0 + u1,
                     "baris_log_baca": len(gb), "baris_log_stres": len(gk)})
        for k_, v_ in zip(("built", "ref", "v0", "v1", "u0", "u1"), (len(eb) + len(ek), ref, v0, v1, u0, u1)):
            tot[k_] += v_
        for m in miss:
            drop_rows.append({"subjek": R, "label": m[0], "indeks_jendela": m[1], "awal_jendela_s": m[2], "alasan": "tidak ada baris di live_predictions (IBI valid < 0.5/s atau perhitungan gagal); alasan rinci tidak tercatat di berkas, hanya di log terminal"})
        if ref != a.warm + max(a.win // a.step - 1, 0):
            dev(f"{R}: jumlah jendela acuan {ref} != {a.warm + max(a.win // a.step - 1, 0)}")
        fu = gb[gb["used"]].head(1)
        if len(fu):
            r_ = fu.iloc[0]
            first_rows.append({"subjek": R, "indeks_baris_baca": int(r_["idx_sesi"]), "awal_jendela_menit_dari_N": (r_["t"] - s["b0"]) / 60,
                               "prediksi_keluar_menit_dari_N": (r_["emit_t"] - s["b0"]) / 60, "emit_t_s": r_["emit_t"]})
        else:
            first_rows.append({"subjek": R, "indeks_baris_baca": None, "awal_jendela_menit_dari_N": None, "prediksi_keluar_menit_dari_N": None, "emit_t_s": None})
    rows.append({"subjek": "GABUNGAN", "terbentuk": tot["built"], "dibuang_acuan": tot["ref"], "validasi_label0": tot["v0"], "validasi_label1": tot["v1"],
                 "dipakai_label0": tot["u0"], "dipakai_label1": tot["u1"], "total_dipakai": tot["u0"] + tot["u1"], "baris_log_baca": sum(r["baris_log_baca"] for r in rows), "baris_log_stres": sum(r["baris_log_stres"] for r in rows)})
    table(rows, title="B1. Jumlah jendela",
          src="live_predictions_gabungan.csv (baris dengan pred kosong = acuan; label, pred), events.csv + meta.json (jumlah jendela yang seharusnya terbentuk: 180 s/30 s dalam blok baca dan blok stres gabungan), selisih = dibuang validasi. Baris acuan = 20 kalibrasi + 5 pemanasan.")
    table(first_rows, title="B2. Prediksi pertama (dari awal fase N)", src="live_predictions_gabungan.csv (t, emit_t, pred), events.csv/meta.json (awal blok baca).")
    table(drop_rows or [{"subjek": "semua", "keterangan": NA + " jendela dibuang karena validasi"}], title="B3. Jendela dibuang karena validasi, alasan per jendela")
    if drop_rows:
        dev("Alasan rinci jendela dibuang karena validasi tidak tercatat di berkas (hanya di log terminal)")
    qcrows = []
    for R, s in S.items():
        gg = s["g"]
        nbad = 0
        for tag in ("b", "k"):
            q = s[tag + "_qc"]
            if q is not None:
                nbad += int((~q["qc_ok"].astype(bool)).sum())
        qcrows.append({"subjek": R, "jendela_qc_gagal_tetap_dipakai(tanpa --qc)": nbad, "baris_qc": sum(len(s[t + "_qc"]) for t in ("b", "k") if s[t + "_qc"] is not None)})
    table(qcrows, title="B4. Jendela yang gagal aturan qc_radar.py tetapi tetap dipakai (QC hanya dicatat)", src="<sesi>/live_qc_<sesi>.csv, kolom qc_ok.")

    # ------------------------------------------------------------------ C
    head("BAGIAN C. Kinerja klasifikasi")
    crow, perm = [], {}
    pool_y, pool_p = [], []
    for R, s in S.items():
        g = s["g"]; u = g[g["used"]]
        y, p = u["label"].to_numpy().astype(int), u["pred"].to_numpy().astype(int)
        m = metrics(y, p)
        try:
            m["AUC"] = roc_auc_score(y, u["skor"])
        except ValueError:
            m["AUC"] = np.nan
        perm[R] = m
        pool_y.append(y); pool_p.append(p)
        crow.append({"subjek": R, "n": len(u), "BA": m["BA"], "F1_macro": m["F1m"], "sensitivitas": m["sens"], "spesifisitas": m["spec"], "TP": m["TP"], "FP": m["FP"], "FN": m["FN"], "TN": m["TN"],
                     "prop_pred_stres_label0": m["pred_stres_label0"], "prop_pred_stres_label1": m["pred_stres_label1"]})
    table(crow, title="C1. Per subjek", src="live_predictions_gabungan.csv: label, pred (hanya baris dengan pred terisi). Proporsi pred stres pada label 0 = FP/(FP+TN); pada label 1 = TP/(TP+FN).")
    yy, pp = np.concatenate(pool_y), np.concatenate(pool_p)
    mp = metrics(yy, pp)
    table([{"": "pooled", "n": len(yy), "BA": mp["BA"], "F1_macro": mp["F1m"], "sensitivitas": mp["sens"], "spesifisitas": mp["spec"], "TP": mp["TP"], "FP": mp["FP"], "FN": mp["FN"], "TN": mp["TN"]}],
          title="C2. Pooled (confusion matrix: baris benar 0/1, kolom prediksi 0/1)", src="gabungan semua baris dengan pred.")
    table([{"benar \\ prediksi": "label 0", "pred 0": mp["TN"], "pred 1": mp["FP"]}, {"benar \\ prediksi": "label 1", "pred 0": mp["FN"], "pred 1": mp["TP"]}])
    srows = []
    for nm, key in (("BA", "BA"), ("F1_macro", "F1m"), ("sensitivitas", "sens"), ("spesifisitas", "spec")):
        mean_, sdp, sds = mm([perm[R][key] for R in S])
        srows.append({"metrik": nm, "rata-rata": mean_, "SD_populasi": sdp, "SD_sampel": sds})
    table(srows, title="C3. Rata-rata antarsubjek (n=5)", src="C1.")
    # raw CSV
    cols = ["subjek", "indeks_sesi", "indeks_dipakai", "menit", "acuan_menit", "sesi", "dipakai", "label_benar", "prediksi", "skor", "mean_ibi_z", "ibi_slope_z", "rsa_lnhf_z"]
    allw = []
    for R, s in S.items():
        g = s["g"].copy()
        g["indeks_dipakai"] = g["used"].cumsum().where(g["used"])
        for _, r in g.iterrows():
            allw.append({"subjek": R, "indeks_sesi": int(r["idx_sesi"]), "indeks_dipakai": (int(r["indeks_dipakai"]) if r["used"] else ""), "menit": r["menit"], "acuan_menit": r["acuan"],
                         "sesi": r["sesi"], "dipakai": int(r["used"]), "label_benar": int(r["label"]), "prediksi": (int(r["pred"]) if r["used"] else ""), "skor": r["skor"],
                         "mean_ibi_z": r["mean_ibi_z"], "ibi_slope_z": r["ibi_slope_z"], "rsa_lnhf_z": r["rsa_lnhf_z"]})
    W = pd.DataFrame(allw, columns=cols)
    W.to_csv(a.out.replace("paket_R1R5", "R1R5_C_jendela_penuh") if False else "R1R5_C_jendela_penuh.csv", index=False)
    W.round(3).to_csv("R1R5_C_jendela.csv", index=False)
    OUT.append("\n**C4. CSV mentah satu baris per jendela** (menit = menit akhir jendela dari awal fase acuan: N untuk baca, S untuk kuis; dipakai=0 = jendela kalibrasi/pemanasan tanpa prediksi; z dihitung dari calib_live.json; juga di R1R5_C_jendela.csv, versi presisi penuh di R1R5_C_jendela_penuh.csv)\n")
    OUT.append("```csv\n" + W.round(3).to_csv(index=False) + "```\n")

    # ------------------------------------------------------------------ D
    head("BAGIAN D. Dinamika prediksi")
    drows = []
    for R, s in S.items():
        g = s["g"]; u = g[g["used"]].reset_index(drop=True)
        y, p = u["label"].to_numpy().astype(int), u["pred"].to_numpy().astype(int)
        st = u[u["sesi"] == "kuis"].reset_index(drop=True)
        hit = np.flatnonzero((st["pred"].to_numpy() == 1) & (st["label"].to_numpy() == 1))
        lat_n = int(hit[0]) if len(hit) else None
        lat_s = float(st.loc[hit[0], "emit_t"] - s["k0"]) if len(hit) else None
        flips = int((np.diff(p) != 0).sum())
        err = (p != y).astype(int)
        best = cur = 0
        for e in err:
            cur = cur + 1 if e else 0
            best = max(best, cur)
        drows.append({"subjek": R, "latensi_jendela_sebelum_stres_benar_pertama": lat_n if lat_n is not None else NA,
                      "indeks_jendela_stres_benar_pertama(1=jendela pertama blok S)": (lat_n + 1) if lat_n is not None else NA,
                      "latensi_detik_dari_awal_S(emit_t)": lat_s, "flip": flips, "flip_dalam_baca": int((np.diff(p[:int((u['sesi'] == 'baca').sum())]) != 0).sum()),
                      "flip_dalam_kuis": int((np.diff(p[int((u['sesi'] == 'baca').sum()):]) != 0).sum()), "salah_berurutan_terpanjang": best, "jendela_salah_total": int(err.sum())})
        if lat_n is None:
            dev(f"{R}: tidak ada prediksi stres benar sepanjang blok S, latensi TIDAK ADA")
    table(drows, title="D1. Latensi, flip, salah berurutan",
          src="live_predictions_gabungan.csv (urutan baca lalu kuis; hanya baris dengan pred). Flip = jumlah perubahan pred antar jendela berurutan sepanjang 23 jendela (termasuk perbatasan baca-kuis). Salah berurutan = pred != label.")
    pd.DataFrame(drows).to_csv("R1R5_D_dinamika.csv", index=False)
    OUT.append("```csv\n" + pd.DataFrame(drows).to_csv(index=False) + "```\n")

    # ------------------------------------------------------------------ E
    head("BAGIAN E. Kualitas IBI radar")
    erows = []
    if not a.skip_raw:
        try:
            import studylib as SL
            from hrv.session import session_start
            have_sl = True
        except Exception as e:                                   # noqa: BLE001
            have_sl = False
            dev(f"Laju pasangan frame tidak dihitung: gagal impor studylib/hrv ({e})")
        for R, s in S.items():
            allc = []
            for tag in ("b", "k"):
                d = s[tag + "dir"]
                tot_c = bad = 0
                for ch in pd.read_csv(os.path.join(d, "radar_raw.csv"), usecols=["type", "hex"], dtype=str, chunksize=20000):
                    sel = ch["type"].str.strip().isin(["0A32", "0A34"])
                    for h in ch.loc[sel, "hex"].fillna(""):
                        tot_c += 1
                        try:
                            ok = len(bytes.fromhex(h.strip())) == 8 * 32 * 4
                        except ValueError:
                            ok = False
                        bad += 0 if ok else 1
                row = {"subjek": R, "sesi": "baseline" if tag == "b" else "kuis", "baris_koleksi(0A32/0A34)": tot_c, "baris_terpotong_dibuang": bad,
                       "persen_terpotong": 100.0 * bad / max(tot_c, 1)}
                if have_sl:
                    t0s = session_start(d)
                    t, A_, C_ = SL.load_tiles(d, t0s)
                    cnt = np.bincount(np.floor(t - t[0]).astype(int))
                    allc.append(cnt)
                    row.update({"pasangan_per_s_rata2": cnt.mean(), "SD_pop": cnt.std(), "SD_sampel": cnt.std(ddof=1), "minimum": int(cnt.min()),
                                "detik_tanpa_pasangan": int((cnt == 0).sum()), "pasangan_total": len(t),
                                "frame_valid_tak_berpasangan": tot_c - bad - 2 * len(t)})
                erows.append(row)
            if have_sl and allc:
                c_ = np.concatenate(allc)
                erows.append({"subjek": R, "sesi": "gabungan", "pasangan_per_s_rata2": c_.mean(), "SD_pop": c_.std(), "SD_sampel": c_.std(ddof=1), "minimum": int(c_.min())})
        table(erows, title="E1. Laju pasangan frame efektif dan baris terpotong",
              src="radar_raw.csv: pasangan A/C dari studylib.load_tiles (cap waktu dev_us dipetakan ke jam host), dihitung per bin 1 detik dari pasangan pertama sampai terakhir; baris terpotong = hex tidak valid atau panjang != 1024 byte pada baris 0A32/0A34 (jalur yang sama dengan load_tiles). Caveat: load_tiles, bukan TileReader live_radar.")
    else:
        table([{"keterangan": NA + " (dilewati --skip-raw)"}], title="E1. Laju pasangan frame")
        dev("Bagian E1 (laju frame, baris terpotong) dilewati (--skip-raw)")
    erows2 = []
    for R, s in S.items():
        qc = pd.concat([s["b_qc"].assign(label=0), s["k_qc"].assign(label=1)], ignore_index=True)
        g = s["g"]
        row = {"subjek": R, "frak_IBI_valid_rata2": qc["qc_valid_frac"].mean(), "n_IBI_valid_rata2": qc["qc_n_ibi"].mean(), "n_IBI_valid_min": int(qc["qc_n_ibi"].min()),
               "n_jendela_qc": len(qc)}
        for lab in (0, 1):
            q, gl = qc[qc["label"] == lab], g[g["label"] == lab]
            row.update({f"frak_valid_L{lab}": q["qc_valid_frac"].mean(), f"n_IBI_L{lab}": q["qc_n_ibi"].mean(), f"mean_IBI_ms_L{lab}_rata2": gl["mean_ibi"].mean(),
                        f"mean_IBI_ms_L{lab}_min": gl["mean_ibi"].min(), f"mean_IBI_ms_L{lab}_maks": gl["mean_ibi"].max()})
        erows2.append(row)
    table(erows2, title="E2. IBI valid per jendela dan mean IBI mentah per label (semua jendela dengan baris log, termasuk kalibrasi)",
          src="live_qc_<sesi>.csv (qc_valid_frac = IBI lolos nn_intervals / (detak-1) di jendela; qc_n_ibi), live_predictions_gabungan.csv (mean_ibi mentah, ms). label 0 = blok baca, label 1 = blok stres.")

    # ------------------------------------------------------------------ F
    head("BAGIAN F. Waktu komputasi")
    frows, srows2, pool = [], [], []
    iv = {}
    for R, s in S.items():
        g = s["g"]
        allc = g["compute_s"].to_numpy()
        pool.append(allc)
        for nm, sub in (("baseline", g[g["sesi"] == "baca"]), ("kuis", g[g["sesi"] == "kuis"]), ("gabungan", g)):
            c = sub["compute_s"].to_numpy()
            frows.append({"subjek": R, "sesi": nm, "langkah": len(c), "rata2_s": c.mean(), "median_s": np.median(c), "p95_s": np.percentile(c, 95), "maks_s": c.max(),
                          ">30s": int((c > 30).sum()), ">15s": int((c > 15).sum())})
        cb, ck = g[g["sesi"] == "baca"]["compute_s"].to_numpy(), g[g["sesi"] == "kuis"]["compute_s"].to_numpy()
        pick = lambda c, ks: {f"langkah_{k}": c[k - 1] for k in ks if k <= len(c)}
        srows2.append({"subjek": R, "sesi": "baseline", "n_langkah": len(cb), **pick(cb, (1, 10, 20, 30)), "langkah_terakhir": cb[-1]})
        srows2.append({"subjek": R, "sesi": "kuis", "n_langkah": len(ck), **pick(ck, (1, 10, 20, 30)), "langkah_terakhir": ck[-1]})
        for tag, nm in (("b", "baseline"), ("k", "kuis")):
            f_ = os.path.join(s[tag + "dir"], "live_predictions.csv")
            if os.path.exists(f_):
                end = os.path.getmtime(f_)
                c = g[g["sesi"] == ("baca" if tag == "b" else "kuis")]["compute_s"].sum()
                m_ = s[tag + "_meta"]
                dur = m_["end_host_t"] - m_["start_host_t"]
                lama = dur / a.speed if a.speed > 0 else c        # --speed 0: tanpa pacing, lama ~ jumlah compute_s
                iv[(R, nm)] = (end - lama, end)
    cp = np.concatenate(pool)
    frows.append({"subjek": "SEMUA", "sesi": "gabungan", "langkah": len(cp), "rata2_s": cp.mean(), "median_s": np.median(cp), "p95_s": np.percentile(cp, 95), "maks_s": cp.max(),
                  ">30s": int((cp > 30).sum()), ">15s": int((cp > 15).sum())})
    table(frows, title="F1. Detik per langkah 30 s (compute_s)", src="live_predictions_gabungan.csv, kolom compute_s (waktu radar_beats per langkah, dihitung ulang dari awal buffer tiap langkah). Persentil 95 = np.percentile linear. Hanya langkah yang menghasilkan baris.")
    table(srows2, cols=["subjek","sesi","n_langkah","langkah_1","langkah_10","langkah_20","langkah_30","langkah_terakhir"], title="F2. Waktu pada langkah ke-1, 10, 20, 30, dan terakhir (per sesi)", src="idem; langkah = urutan baris dalam sesi.")
    # kondisi: tumpang tindih
    ivr = []
    keys = list(iv)
    for i, k1 in enumerate(keys):
        ov = [f"{k2[0]}/{k2[1]}:{max(0.0, min(iv[k1][1], iv[k2][1]) - max(iv[k1][0], iv[k2][0])):.0f}s" for k2 in keys if k2 != k1 and k2[0] != k1[0]
              and min(iv[k1][1], iv[k2][1]) - max(iv[k1][0], iv[k2][0]) > 0]
        ivr.append({"subjek": k1[0], "sesi": k1[1], "perkiraan_mulai": dt.datetime.fromtimestamp(iv[k1][0]).strftime("%Y-%m-%d %H:%M:%S"),
                    "selesai_(mtime)": dt.datetime.fromtimestamp(iv[k1][1]).strftime("%H:%M:%S"), "tumpang_tindih_dengan_replay_lain": ", ".join(ov) or "tidak ada"})
    table(ivr, title="F3. Kondisi pengukuran: perkiraan waktu jalan replay (mtime keluaran dikurangi durasi rekaman / --speed)", src="mtime <sesi>/live_predictions.csv dan durasi rekaman sesi (meta.json: end_host_t - start_host_t) dibagi --speed (bila --speed 0: jumlah compute_s). Perkiraan; replay --speed 1 berjalan kira-kira selama rekaman.")
    table([{"item": "komputer (dinyatakan peneliti)", "nilai": "ASUS VivoBook X415MA, Celeron N4020, RAM 3,64 GiB"}, {"item": "lscpu saat paket dijalankan", "nilai": (subprocess.run("lscpu | grep 'Model name'", shell=True, capture_output=True, text=True).stdout.strip() or NA)},
           {"item": "aplikasi lain saat replay", "nilai": (a.aplikasi_lain + " (dinyatakan peneliti)") if a.aplikasi_lain else "ADA (dinyatakan peneliti; jenis tidak dirinci)"},
           {"item": "replay paralel", "nilai": "lihat F3"}, {"item": "CPU/RAM puncak", "nilai": NA}, {"item": "mode", "nilai": f"replay --speed {a.speed:g}, bukan --watch saat perekaman; perekam dan server kuis tidak berjalan"}],
          title="F4. Kondisi lain")
    dev("CPU dan RAM puncak saat replay tidak tercatat")
    dev("Waktu komputasi berasal dari replay pada laptop dengan aplikasi lain berjalan dan, per F3, beberapa replay berjalan bersamaan; bukan waktu di bawah beban perekam live")

    # ------------------------------------------------------------------ G
    head("BAGIAN G. Live versus replay")
    grows = []
    for nm in ("replay_realtime_lag0.csv", "replay_offline.csv"):
        if os.path.exists(nm):
            rp = pd.read_csv(nm)
            for R, s in S.items():
                sub = rp[rp["subject"] == int(s["P"].split("_")[0][1:])] if "subject" in rp else rp.iloc[0:0]
                if len(sub) and "pred" in sub:
                    g = s["g"][s["g"]["used"]]
                    mg = g.merge(sub[["session", "t", "pred"]].rename(columns={"pred": "pred_replay"}), left_on=["session", "t"], right_on=["session", "t"], how="inner")
                    grows.append({"berkas": nm, "subjek": R, "n_cocok": len(mg), "BA_live_replay": metrics(g["label"], g["pred"])["BA"],
                                  "BA_replay_radar.py": metrics(mg["label"], mg["pred_replay"])["BA"] if len(mg) else None,
                                  "jendela_beda": int((mg["pred"] != mg["pred_replay"]).sum())})
    if grows:
        table(grows, title="G1. live_radar.py --replay vs replay_radar.py (berkas keluaran lama di folder kerja)", src="replay_*.csv (kolom subject, session, t, pred) dicocokkan dengan live_predictions_gabungan.csv; tanggal berkas replay lama mungkin lebih tua dari kode sekarang.")
    table([{"item": "BA live sungguhan vs replay untuk R1-R5", "nilai": NA + ": tidak ada hasil live_radar.py --watch yang tersimpan untuk R1-R5 (P09 sempat dijalankan --watch, hasilnya tertimpa replay)"}], title="G2.")
    dev("Bagian G: tidak ada hasil live sungguhan (--watch) yang tersimpan untuk R1-R5; tidak ada perbandingan live vs replay")

    # ------------------------------------------------------------------ H
    head("BAGIAN H. Arah fitur pada data radar")
    hr_, mean_by = [], {}
    for R, s in S.items():
        g = s["g"][s["g"]["used"]]
        for lab in (0, 1):
            mean_by[(R, lab)] = g[g["label"] == lab][[f + "_z" for f in F]].mean()
        hr_.append({"subjek": R, **{f"{f}_z_L0": mean_by[(R, 0)][f + "_z"] for f in F}, **{f"{f}_z_L1": mean_by[(R, 1)][f + "_z"] for f in F}})
    table(hr_, title="H1. Rata-rata skor-z per label per subjek (jendela dipakai)", src="live_predictions_gabungan.csv (mean_ibi, ibi_slope, rsa_lnhf mentah) dan calib_live.json (mu, sd): z = (mentah - mu) / sd.")
    h2 = []
    for f in F:
        m0 = [mean_by[(R, 0)][f + "_z"] for R in S]; m1 = [mean_by[(R, 1)][f + "_z"] for R in S]
        d = np.array(m1) - np.array(m0)
        sg = np.sign(d.mean())
        h2.append({"fitur": f, "rata2_L0": np.mean(m0), "rata2_L1": np.mean(m1), "selisih(L1-L0)": d.mean(), "SD_antarsubjek_pop": d.std(), "SD_antarsubjek_sampel": d.std(ddof=1),
                   "subjek_searah": int((np.sign(d) == sg).sum()), "n_subjek": len(d), "arah": "naik" if sg > 0 else "turun"})
    table(h2, title="H2. Antarsubjek (selisih per subjek = rata-rata L1 - rata-rata L0; SD dari selisih per subjek)", src="H1.")
    allu = pd.concat([s["g"][s["g"]["used"]] for s in S.values()])
    cm = allu[[f + "_z" for f in F]].corr()
    table([{"": i, **{c: cm.loc[i, c] for c in cm.columns}} for i in cm.index], title="H3. Korelasi Pearson antar fitur dasar (seluruh jendela dipakai, n=%d, semua subjek digabung)" % len(allu), src="idem.")

    # ------------------------------------------------------------------ I
    head("BAGIAN I. Pemeriksaan")
    irows = []
    for R, s in S.items():
        g = s["g"]; u = g[g["used"]]
        cc = [c for c in g.columns if c.startswith("c_")]
        d1 = (u[cc].sum(axis=1) + intercept - u["skor"]).abs().max()
        d2 = (u["skor_rekon"] - u["skor"]).abs().max()
        d3 = int((u["pred_rekon"] != u["pred"]).sum())
        cal_mu = np.abs(g[g["sesi"] == "baca"][F].head(a.warm).mean().to_numpy() - s["mu"]).max()
        cal_sd = np.abs(g[g["sesi"] == "baca"][F].head(a.warm).std(ddof=1).to_numpy() + 1e-9 - s["sd"]).max()
        nan_f = int(g[F].isna().any(axis=1).sum()) + int(u[["skor", "pred"]].isna().any(axis=1).sum())
        nopred = int((g["pred"].isna()).sum()) - int((g[g["sesi"] == "baca"]["pred"].isna()).sum())
        irows.append({"subjek": R, "maks_abs(sum(c_*)+intercept-skor)": d1, "maks_abs(skor_rekonstruksi-skor)": d2, "pred_rekon_beda": d3,
                      "maks_abs(mu_hitung-mu_json)": cal_mu, "maks_abs(sd_hitung-sd_json)": cal_sd, "jendela_NaN": nan_f, "tanpa_prediksi_di_luar_25_acuan": nopred})
    table(irows, title="I1. Pemeriksaan numerik", src="live_predictions_gabungan.csv (c_*, skor, pred), model (intercept, scaler, coef) dan rekonstruksi z dari calib_live.json; mu/sd dari 20 baris baca pertama (ddof=1, +1e-9).")
    orow = []
    for R, s in S.items():
        g = s["g"]; u = g[g["used"]]
        dm = g.groupby("session")["mean_ibi"].diff().abs()
        big = g.loc[dm > 40, ["session", "idx_sesi", "t", "mean_ibi"]]
        qcb = [(t, q.loc[~q["qc_ok"].astype(bool), "t"].round(1).tolist()) for t, q in ((t_, s[t_ + "_qc"]) for t_ in ("b", "k")) if q is not None]
        orow.append({"subjek": R, "AUC_skor": perm[R]["AUC"], "skor_rata2_L0": u[u["label"] == 0]["skor"].mean(), "skor_rata2_L1": u[u["label"] == 1]["skor"].mean(),
                     "jendela_pred_stres": int((u["pred"] == 1).sum()), "lompatan_mean_ibi>40ms_antarjendela": "; ".join(f"{r.session[-15:]}#{int(r.idx_sesi)}:{r.mean_ibi:.0f}" for r in big.itertuples()) or "tidak ada",
                     "qc_gagal(t_awal_jendela)": "; ".join(f"{t}:{l}" for t, l in qcb if l) or "tidak ada"})
    table(orow, title="I2. Hal yang mencolok (fakta saja)", src="live_predictions_gabungan.csv, live_qc_*.csv.")
    chk = []
    allt = np.concatenate([np.diff(s["g"][s["g"]["sesi"] == "baca"]["t"].to_numpy()) for s in S.values()])
    chk.append(("jendela 180 s, langkah 30 s", f"selisih t antar jendela baca: min {allt.min():.3f}, maks {allt.max():.3f} s; jendela 180 s dari argumen bawaan --win (tidak tercatat di CSV)", "sesuai" if np.allclose(allt, a.step, atol=0.01) else "DEVIASI"))
    refs = {R: int(s["g"][s["g"]["sesi"] == "baca"]["pred"].isna().sum()) for R, s in S.items()}
    chk.append(("20 kalibrasi + 5 tumpang tindih dibuang", f"baris baca tanpa pred per subjek: {refs}", "sesuai" if set(refs.values()) == {25} else "DEVIASI"))
    mn = min(int(q["qc_n_ibi"].min()) for s in S.values() for q in (s["b_qc"], s["k_qc"]))
    chk.append(("IBI valid minimal 0,5 per detik (=90 per 180 s)", f"minimum qc_n_ibi seluruh jendela: {mn}", "sesuai" if mn >= 90 else "DEVIASI"))
    chk.append(("IBI 300-2000 ms", "studylib.nn_intervals: 0.3 s < IBI < 2.0 s (batas eksklusif); tak bisa diverifikasi dari CSV", "sesuai (dari kode)"))
    chk.append(("penyimpangan > 30% dari median 11 detak dianggap tidak valid",
                "radar_hrv.artifact_flags: median dari IBI[i-5 : i+6] pada SEMUA interval (termasuk di luar 300-2000 ms) dan jumlah tetangga berkurang di tepi; skrip WESAD memberi NaN pada IBI di luar rentang dulu lalu median bergulir 11 dengan min_periods=3", "DEVIASI (kecil)"))
    chk.append(("lag 0", f"argumen --lag 0 pada perintah dan 'jeda: 0 s' di log terminal; replay --speed {a.speed:g}, bukan --watch saat perekaman", "sesuai; mode replay"))
    chk.append(("satu denyut per siklus demodulasi fase", "radar_hrv.demod_beats: satu denyut per kelipatan 2*pi fase; refine=False", "sesuai (dari kode)"))
    chk.append(("warmup baseline sama antar subjek", "meta.json warmup_s: " + ", ".join(f"{r}={s['b_meta'].get('warmup_s'):g}" for r, s in S.items()), "DEVIASI" if len(ws) > 1 else "sesuai"))
    chk.append(("fitur sama dengan wesad_hrv_loso.py", "analyze_radar.features: sama formula (welch 4 Hz, HF 0.15-0.40 Hz); WESAD juga mensyaratkan min-frac (0.0, tidak aktif)", "sesuai"))
    chk.append(("blok stres tunggal kontinu", f"tiga tes digabung; jeda antar tes {min(GAPS):.3f}-{max(GAPS):.3f} s dilintasi jendela (WESAD: satu blok kontinu)", "DEVIASI (kecil) terhadap WESAD"))
    table([{"butir rancangan": c[0], "fakta": c[1], "status": c[2]} for c in chk], title="I3. Kesesuaian dengan rancangan", src="berkas dan kode seperti disebut di kolom fakta.")
    for c in chk:
        if c[2].startswith("DEVIASI"):
            dev(f"{c[0]}: {c[1]}")

    head("TIDAK ADA / DEVIASI")
    for d in DEV:
        OUT.append(f"- {d}")
    OUT.append("- Parameter yang dipilih/diubah memakai data R1-R5: tidak bisa dibaca dari berkas (isi manual oleh peneliti)")
    OUT.append("- Hasil dengan --qc (aturan QC 27 Nov, toleransi HR lama dan baru): tidak dimasukkan, sesuai keputusan peneliti")
    open(a.out + ".md", "w").write("\n".join(OUT) + "\n")
    print("ditulis:", a.out + ".md", "| R1R5_C_jendela.csv | R1R5_C_jendela_penuh.csv | R1R5_D_dinamika.csv")


if __name__ == "__main__":
    main()
