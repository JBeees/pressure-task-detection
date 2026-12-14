#!/usr/bin/env python3
"""xai_package.py - data Subbab 5.3.2 (XAI pada data radar). BACA-SAJA.

Membaca: data/<P>/live_predictions_gabungan.csv, model_LogReg_180s.joblib, data/<P>/calib_live.json.
Tidak membaca radar_raw.csv, tidak menjalankan pengolahan sinyal/replay, tidak mengubah berkas yang ada.
Menulis hanya berkas baru berawalan R1R5_xai (R1R5_xai.md, R1R5_xai_T1..T6.csv, R1R5_xai_C1_jendela.csv,
R1R5_xai_diverging.png/.pdf). Grafik butuh matplotlib; lewati dengan --no-plot.

    uv run xai_package.py
"""
import argparse, json, os
import numpy as np, pandas as pd, joblib

NA = "TIDAK ADA"
F = ["mean_ibi", "ibi_slope", "rsa_lnhf"]
GRP = {"mean_IBI": ("c_mean_ibi", "c_mean_ibi_m10"), "tren_IBI": ("c_ibi_slope", "c_ibi_slope_m10"), "ln_HF": ("c_rsa_lnhf", "c_rsa_lnhf_m10")}
GN = list(GRP)
OUT, NOTES = [], []


def fm(v, nd=3):
    if v is None:
        return NA
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            return "NaN"
        return f"{(0.0 if abs(v) < 0.0005 else v):.{nd}f}"
    return str(v)


def table(rows, cols=None, title=None, src=None):
    if title:
        OUT.append(f"\n**{title}**\n")
    cols = cols or list(rows[0].keys())
    OUT.append("| " + " | ".join(cols) + " |")
    OUT.append("|" + "|".join(["---"] * len(cols)) + "|")
    for r in rows:
        OUT.append("| " + " | ".join(fm(r.get(c)) for c in cols) + " |")
    OUT.append(f"\nSumber: {src}\n" if src else "")


def sds(x):
    x = np.asarray(x, float)
    return x.std(), (x.std(ddof=1) if len(x) > 1 else np.nan)


def same(x):
    """jumlah nilai yang tandanya sama dengan tanda rata-ratanya"""
    x = np.asarray(x, float)
    m = x.mean()
    return int((np.sign(x) == np.sign(m)).sum()) if m != 0 else 0


def plot_diverging(t2, prefix):
    """Batang divergen: kontribusi bertanda rata-rata per fitur dasar (panel), subjek (baris), fase (warna). Sumber: T2."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    t = pd.DataFrame(t2)
    subs = list(dict.fromkeys(t["subjek"]))
    col = {"baca": "#4C72B0", "kuis": "#DD8452"}
    lab = {"mean_IBI": "Mean IBI", "tren_IBI": "Tren IBI", "ln_HF": "ln HF"}
    vals = t[GN].to_numpy(float)
    lo, hi = min(vals.min(), 0.0), max(vals.max(), 0.0)
    span = max(hi - lo, 1e-9)
    xl = (lo - 0.20 * span, hi + 0.20 * span)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(1, len(GN), figsize=(11, 5.0), sharex=True, sharey=True)
    h = 0.36
    for ax, gname in zip(np.atleast_1d(axs), GN):
        for i, s_ in enumerate(subs):
            for fase, off in (("baca", -h / 2), ("kuis", h / 2)):
                v = float(t[(t["subjek"] == s_) & (t["fase"] == fase)][gname].iloc[0])
                ax.barh(i + off, v, height=h, color=col[fase])
                ax.text(v + (0.015 if v >= 0 else -0.015) * span, i + off, f"{v:+.3f}", va="center",
                        ha="left" if v >= 0 else "right", fontsize=7)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_title(lab[gname])
        ax.set_yticks(range(len(subs))); ax.set_yticklabels(subs); ax.invert_yaxis()
        ax.set_xlim(*xl); ax.grid(axis="x", alpha=0.25)
        ax.set_xlabel("Kontribusi bertanda rata-rata\n\u2190 tanpa tekanan | tugas \u2192")
    fig.legend(handles=[Patch(color=col["baca"], label="baca (label 0)"), Patch(color=col["kuis"], label="kuis (label 1)")],
               loc="lower center", ncol=2, frameon=False)
    fig.suptitle("Kontribusi bertanda per fitur dasar, per fase, per subjek (LogReg, data radar R1-R5)", fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(prefix + "_diverging.png", dpi=300)
    fig.savefig(prefix + "_diverging.pdf")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--model", default="model_LogReg_180s.joblib")
    ap.add_argument("--map", default="R1=P04_S1,R2=P06_S1,R3=P07_S1,R4=P08_S1,R5=P09_S1")
    ap.add_argument("--prefix", default="R1R5_xai")
    ap.add_argument("--no-plot", action="store_true", help="lewati grafik batang divergen")
    a = ap.parse_args()
    MAP = dict(x.split("=") for x in a.map.split(","))

    M = joblib.load(a.model)
    pipe, feats = M["model"], M["feats"]
    steps = getattr(pipe, "steps", None)
    scaler = steps[0][1] if steps else None
    lr = steps[-1][1] if steps else pipe
    intercept, coef = float(lr.intercept_[0]), np.asarray(lr.coef_[0], float)
    exp_feats = F + [f + "_m10" for f in F]
    if feats != exp_feats:
        NOTES.append(f"urutan fitur model berbeda dari yang diasumsikan: {feats}")

    allw, chk, per = [], [], {}
    for R, P in MAP.items():
        pdir = os.path.join(a.data, P)
        g = pd.read_csv(os.path.join(pdir, "live_predictions_gabungan.csv"))
        miss = [c for grp in GRP.values() for c in grp if c not in g.columns]
        if miss:
            raise SystemExit(f"{P}: kolom hilang di live_predictions_gabungan.csv: {miss}")
        used = g["pred"].notna()
        u = g[used].copy()
        for gname, (c1, c2) in GRP.items():
            u[gname] = u[c1] + u[c2]
        cc = [c for grp in GRP.values() for c in grp]
        u["fase"] = np.where(u["label"] == 0, "baca", "kuis")
        u["subjek"] = R
        # pemeriksaan
        d_all = float((u[cc].sum(axis=1) + intercept - u["skor"]).abs().max())
        d_grp = float((u[GN].sum(axis=1) + intercept - u["skor"]).abs().max())
        sign_bad = int(((u["skor"] > 0).astype(int) != u["pred"].astype(int)).sum())
        zero_sc = int((u["skor"] == 0).sum())
        n_b, n_k = int((u["fase"] == "baca").sum()), int((u["fase"] == "kuis").sum())
        nan_c = int(u[cc + ["skor", "pred", "label"]].isna().any(axis=1).sum())
        sess_bad = int(((u["label"] == 0) != u["session"].astype(str).str.contains("baseline")).sum()) if "session" in u else None
        # rekonstruksi c_* dari calib_live.json (hanya baca)
        d_rec = None
        cp = os.path.join(pdir, "calib_live.json")
        if os.path.exists(cp) and scaler is not None and feats == exp_feats:
            cal = json.load(open(cp))
            mu = np.array([cal["mu"][f] for f in F]); sd = np.array([cal["sd"][f] for f in F])
            Xall = np.zeros((len(g), 6))
            for sess in g["session"].unique():
                ix = np.flatnonzero((g["session"] == sess).to_numpy())
                z = (g.loc[g.index[ix], F].to_numpy() - mu) / sd
                m10 = np.array([z[max(0, i - 9):i + 1].mean(0) for i in range(len(z))])
                Xall[ix] = np.column_stack([z, m10])
            rec = coef * (Xall - scaler.mean_) / scaler.scale_
            rec_df = pd.DataFrame(rec, columns=exp_feats, index=g.index)
            cmap = {"mean_ibi": "c_mean_ibi", "ibi_slope": "c_ibi_slope", "rsa_lnhf": "c_rsa_lnhf",
                    "mean_ibi_m10": "c_mean_ibi_m10", "ibi_slope_m10": "c_ibi_slope_m10", "rsa_lnhf_m10": "c_rsa_lnhf_m10"}
            d_rec = float(max((rec_df.loc[u.index, f] - u[cmap[f]]).abs().max() for f in exp_feats))
        chk.append({"subjek": R, "n_baca": n_b, "n_kuis": n_k, "maks_abs_sum(c_*)+intersep-skor": d_all, "maks_abs_sum(3 kelompok)+intersep-skor": d_grp,
                    "tanda_skor!=pred": sign_bad, "skor_tepat_0": zero_sc, "baris_NaN": nan_c, "label-vs-sesi_tak_cocok": sess_bad,
                    "maks_abs_c_*-rekonstruksi(coef*z)": d_rec})
        per[R] = u
        allw.append(u)
    W = pd.concat(allw, ignore_index=True)

    OUT.append("# Data Subbab 5.3.2 - XAI pada data radar MR60BHA2 (R1-R5, replay tanpa QC)")
    OUT.append("\nAnalisis baca-saja. Jendela dipakai = baris dengan pred terisi. Kontribusi kelompok = c_fitur + c_fitur_m10 (intersep tidak dimasukkan). fase baca = label 0, kuis = label 1. SD populasi = np.std, SD sampel = ddof 1.\n")

    # T1
    t1 = []
    for R in MAP:
        u = per[R]
        mag = np.array([u[g_].abs().mean() for g_ in GN]); mag = mag / mag.sum()
        t1.append({"subjek": R, **dict(zip(GN, mag)), "jumlah": mag.sum()})
    arr = {g_: [r[g_] for r in t1] for g_ in GN}
    for nm, fn in (("rata-rata", lambda x: np.mean(x)), ("SD populasi", lambda x: np.std(x)), ("SD sampel", lambda x: np.std(x, ddof=1))):
        t1.append({"subjek": nm, **{g_: fn(arr[g_]) for g_ in GN}, "jumlah": "-"})
    table(t1, title="T1. Besar pengaruh per subjek (rata-rata |kontribusi kelompok|, dinormalisasi jumlah = 1; 23 jendela, kedua fase)", src="live_predictions_gabungan.csv (kolom c_*), jendela dengan pred terisi.")

    # T2
    t2, sm = [], {}
    for R in MAP:
        for fase in ("baca", "kuis"):
            s_ = per[R][per[R]["fase"] == fase]
            vals = {g_: s_[g_].mean() for g_ in GN}
            sm[(R, fase)] = vals
            t2.append({"subjek": R, "fase": fase, **vals, "n_jendela": len(s_)})
    table(t2, title="T2. Arah per subjek per fase (rata-rata kontribusi bertanda; positif = ke arah stres)", src="idem; fase dari label (0 = baca, 1 = kuis).")

    # T3
    t3 = []
    for fase in ("baca", "kuis"):
        for g_ in GN:
            x = [sm[(R, fase)][g_] for R in MAP]
            p_, s_ = sds(x)
            t3.append({"fase": fase, "kelompok": g_, "rata-rata": np.mean(x), "SD_populasi": p_, "SD_sampel": s_, "subjek_searah(dari 5)": same(x)})
    table(t3, title="T3. Ringkasan antarsubjek per fase (dari T2)", src="T2. Searah = tanda nilai subjek sama dengan tanda rata-ratanya.")

    # T4
    t4 = []
    for R in MAP:
        t4.append({"subjek": R, **{g_: sm[(R, "kuis")][g_] - sm[(R, "baca")][g_] for g_ in GN}})
    d4 = {g_: [r[g_] for r in t4] for g_ in GN}
    t4 += [{"subjek": "rata-rata", **{g_: np.mean(d4[g_]) for g_ in GN}}, {"subjek": "SD populasi", **{g_: np.std(d4[g_]) for g_ in GN}},
           {"subjek": "SD sampel", **{g_: np.std(d4[g_], ddof=1) for g_ in GN}}, {"subjek": "subjek_searah(dari 5)", **{g_: same(d4[g_]) for g_ in GN}}]
    table(t4, title="T4. Selisih kuis minus baca per subjek (kontribusi bertanda rata-rata fase)", src="T2.")

    # T5
    t5 = []
    for R in MAP:
        for fase in ("baca", "kuis"):
            s_ = per[R][per[R]["fase"] == fase]
            v = sm[(R, fase)]
            tot = sum(v.values()) + intercept
            t5.append({"subjek": R, "fase": fase, "skor_rata2": s_["skor"].mean(), **v, "intersep": intercept, "jumlah(3 kelompok+intersep)": tot, "selisih_thd_skor_rata2": tot - s_["skor"].mean()})
    table(t5, title="T5. Skor keputusan rata-rata dan komponennya per fase (kelompok = rata-rata kontribusi bertanda)", src="T2 dan model_LogReg_180s.joblib (intersep).")

    # T6
    table(chk, title="T6. Pemeriksaan wajib", src=f"live_predictions_gabungan.csv, model (intersep = {intercept:.3f}, harapan 0.613), calib_live.json (rekonstruksi coef*z, pemeriksaan tambahan).")
    table([{"item": "intersep model", "nilai": intercept}, {"item": "selisih terhadap 0.613", "nilai": abs(intercept - 0.613)},
           {"item": "total jendela dipakai", "nilai": len(W)}, {"item": "baca / kuis", "nilai": f"{int((W['fase']=='baca').sum())} / {int((W['fase']=='kuis').sum())}"}])

    # C1
    c1 = W.assign(c_mean_ibi_grup=W["mean_IBI"], c_tren_ibi_grup=W["tren_IBI"], c_ln_hf_grup=W["ln_HF"])[
        ["subjek", "fase", "label", "pred", "skor", "c_mean_ibi_grup", "c_tren_ibi_grup", "c_ln_hf_grup"]].copy()
    c1["label"] = c1["label"].astype(int); c1["pred"] = c1["pred"].astype(int)
    c1r = c1.round(3)
    OUT.append(f"\n**C1. CSV mentah satu baris per jendela dipakai ({len(c1)} baris)**\n")
    OUT.append("```csv\n" + c1r.to_csv(index=False) + "```\n")

    # catatan
    for r in chk:
        if (r["n_baca"], r["n_kuis"]) != (10, 13):
            NOTES.append(f"{r['subjek']}: jumlah jendela baca/kuis = {r['n_baca']}/{r['n_kuis']} (harapan 10/13)")
        for k in ("maks_abs_sum(c_*)+intersep-skor", "maks_abs_sum(3 kelompok)+intersep-skor"):
            if r[k] > 1e-6:
                NOTES.append(f"{r['subjek']}: {k} = {r[k]:.6f} (> 1e-6)")
        if r["tanda_skor!=pred"]:
            NOTES.append(f"{r['subjek']}: {r['tanda_skor!=pred']} jendela dengan tanda skor tidak cocok dengan pred")
        if r["baris_NaN"]:
            NOTES.append(f"{r['subjek']}: {r['baris_NaN']} jendela dipakai dengan nilai NaN di c_*/skor/pred/label")
        if r["label-vs-sesi_tak_cocok"]:
            NOTES.append(f"{r['subjek']}: {r['label-vs-sesi_tak_cocok']} jendela label tidak cocok dengan nama sesi (baseline/kuis)")
        if r["maks_abs_c_*-rekonstruksi(coef*z)"] is not None and r["maks_abs_c_*-rekonstruksi(coef*z)"] > 1e-6:
            NOTES.append(f"{r['subjek']}: c_* berbeda dari rekonstruksi coef*(x-mean)/scale, maks {r['maks|c_*-rekonstruksi(coef*z)|']:.6f}")
        if r["maks_abs_c_*-rekonstruksi(coef*z)"] is None:
            NOTES.append(f"{r['subjek']}: rekonstruksi c_* dari calib_live.json tidak dilakukan (berkas/scaler/urutan fitur tidak tersedia)")
    if abs(intercept - 0.613) > 0.0005:
        NOTES.append(f"intersep model {intercept:.6f} tidak sama dengan 0.613 (toleransi pembulatan 0.0005)")
    NOTES.append("c_* dibaca dari live_predictions_gabungan.csv; tidak dihitung ulang untuk T1-T5 (hanya dibandingkan di T6)")
    NOTES.append("Hanya jendela dengan pred terisi dipakai; baris kalibrasi/pemanasan (25 per subjek) tidak dipakai")
    OUT.append("\n## Catatan (fakta saja)\n")
    for n in NOTES:
        OUT.append(f"- {n}")

    p = a.prefix
    open(p + ".md", "w").write("\n".join(OUT) + "\n")
    for nm, rows in (("T1", t1), ("T2", t2), ("T3", t3), ("T4", t4), ("T5", t5), ("T6", chk)):
        pd.DataFrame(rows).round(3).to_csv(f"{p}_{nm}.csv", index=False)
    c1r.to_csv(f"{p}_C1_jendela.csv", index=False)
    if not a.no_plot:
        try:
            plot_diverging(t2, p)
            print("grafik:", p + "_diverging.png / .pdf")
        except ImportError:
            print("matplotlib tidak terpasang; grafik dilewati (pasang matplotlib atau pakai --no-plot)")
    print("ditulis:", p + ".md", f"| {p}_T1..T6.csv | {p}_C1_jendela.csv")


if __name__ == "__main__":
    main()
