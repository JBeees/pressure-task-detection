import argparse, pickle, warnings
warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import neurokit2 as nk
from scipy.signal import butter, sosfiltfilt, welch, detrend, resample_poly
from scipy.integrate import trapezoid
from joblib import Parallel, delayed
from joblib import Parallel, delayed, dump
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.inspection import permutation_importance
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
ap = argparse.ArgumentParser()
# di bagian argparse, setelah --warm
ap.add_argument("--nonoverlap", action="store_true",
                help="hitung SD/MAD hanya dari jendela acuan yang tidak tumpang tindih")
ap.add_argument("--norm", choices=["none", "subj", "baseline", "calib", "calib-s", "calib-mad", "baseline-x"], default="calib-s",
                help="none | subj (mean/sd semua jendela subjek) | baseline (mean/sd jendela baseline) "
                     "| calib (mean --warm jendela pertama, lalu dibuang) | calib-s (calib + dibagi sd jendela itu) | calib-mad (median --warm jendela pertama, dibagi 1,4826*MAD)")
ap.add_argument("--warm", type=int, default=20, help="jumlah jendela kalibrasi untuk --norm calib")
ap.add_argument("--per-fold", action="store_true")
ap.add_argument("--per-label", action="store_true", help="recall per label: 0=N/A, 1=stress")
ap.add_argument("--tune", action="store_true", help="nested tuning C/gamma untuk LogReg dan SVM")
ap.add_argument("--snap", action="store_true", help="geser tiap R-peak ke titik tertinggi |ECG| dalam +-40 ms")
ap.add_argument("--ztf", choices=["none", "signlog"], default="none", help="transformasi setelah z-score: signlog = sign(z)*log1p(|z|), menekan ekor panjang")
ap.add_argument("--train-ref", action="store_true", help="jendela acuan/lewati subjek latih ikut jadi data latih (subjek uji tetap tidak)")
ap.add_argument("--min-class", type=int, default=5, help="subjek dibuang jika jendela salah satu label < nilai ini")
ap.add_argument("--data-dir", default="WESAD", help="folder berisi S2/S2.pkl dst")
ap.add_argument("--out-dir", default="processed_wesad")
ap.add_argument("--windows", default="180")
ap.add_argument("--step", type=int, default=30, help="geser jendela (detik)")
ap.add_argument("--jobs", type=int, default=-1)
ap.add_argument("--min-beats", type=float, default=0.5, help="min IBI valid per detik window")
ap.add_argument("--min-frac", type=float, default=0.0, help="min fraksi beat valid per window")
ap.add_argument("--multiclass", action="store_true", help="latih 3 kelas baseline/amusement/stress, prediksi digabung ke biner")
ap.add_argument("--ctx", default="10", help="rata-rata kausal K jendela terakhir, mis. 5 atau 3,5")
ap.add_argument("--shap", action="store_true", help="hitung SHAP (mean |SHAP| per fitur) pada subjek uji tiap fold")
ap.add_argument("--rsa-resp", choices=["none", "add", "replace"], default="none",
                help="RSA berbasis sinyal napas (RESP dada): none = tidak dipakai | add = tambah fitur rsa_lnhf_resp "
                     "| replace = rsa_lnhf dihitung ulang dengan band HF yang berpusat di frekuensi napas")
ap.add_argument("--rsa-half-bw", type=float, default=0.1,
                help="setengah lebar band HF (Hz) di sekitar frekuensi napas untuk --rsa-resp")
ap.add_argument("--save-model", default="",
                help="model yang dilatih ulang pada semua subjek lalu disimpan, mis. LogReg atau LogReg,SVM")
args = ap.parse_args()

data_dir, out_dir = Path(args.data_dir), Path(args.out_dir)
out_dir.mkdir(exist_ok=True)
TAG = args.norm + ("" if args.rsa_resp == "none" else f"_resp-{args.rsa_resp}")
SFX = TAG[len(args.norm):]   # akhiran nama file agar hasil tidak saling menimpa

SUBJECTS = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17]
FS = 700
FR = 35                          # laju sampel RESP setelah di-downsample (700 / 20)
RESP_LO, RESP_HI = 0.10, 0.70    # rentang pencarian puncak napas (Hz)
sos_r = butter(2, [0.1, 0.8], btype="bandpass", fs=FR, output="sos")
FEATS = ["mean_ibi", "ibi_slope", "rsa_lnhf"]
if args.rsa_resp == "add":
    FEATS.append("rsa_lnhf_resp")
CTX = [int(k) for k in args.ctx.split(",") if k]
XF = list(FEATS) + [f"{f}_m{k}" for k in CTX for f in FEATS]
# label asli WESAD: 1 baseline, 2 stress, 3 amusement, (4 meditation & lainnya dibuang)
LABEL_ENC = {1: 0, 3: 0, 2: 1}
CLS_ENC = {1: 0, 3: 1, 2: 2}   # baseline, amusement, stress
# ---------- 1) ECG mentah -> R-peak -> IBI (di-cache) ----------
sos = butter(4, [0.5, 40], btype="bandpass", fs=FS, output="sos")
cache = out_dir / ("beats_snap.pkl" if args.snap else "beats.pkl")
beats = pickle.load(open(cache, "rb")) if cache.exists() else {}
labs, resp = {}, {}
for s in SUBJECTS:
    p = pickle.load(open(data_dir / f"S{s}" / f"S{s}.pkl", "rb"), encoding="latin1")
    labs[s] = np.asarray(p["label"]).astype(int)
    if args.rsa_resp != "none":
        r = np.asarray(p["signal"]["chest"]["Resp"], dtype=float).ravel()
        resp[s] = sosfiltfilt(sos_r, resample_poly(r, 1, FS // FR))
    if s in beats:
        continue
    print(f"[ECG] subjek {s}")
    ecg = sosfiltfilt(sos, np.asarray(p["signal"]["chest"]["ECG"], dtype=float).ravel())
    _, info = nk.ecg_peaks(ecg, sampling_rate=FS, method="neurokit")
    pk = np.asarray(info["ECG_R_Peaks"])
    if args.snap:
        R = int(0.04 * FS)
        pk = np.unique([max(x - R, 0) + int(np.argmax(np.abs(ecg[max(x - R, 0):x + R + 1]))) for x in pk])
    ibi = np.full(len(pk), np.nan)
    ibi[1:] = np.diff(pk) / FS * 1000
    ibi[(ibi < 300) | (ibi > 2000)] = np.nan
    med = pd.Series(ibi).rolling(11, center=True, min_periods=3).median().to_numpy()
    ibi[np.abs(ibi - med) > 0.3 * med] = np.nan
    beats[s] = (pk / FS, ibi)   # waktu beat (detik dari awal rekaman), IBI (ms)
    pickle.dump(beats, open(cache, "wb"))

# ---------- 2) tiga fitur per jendela ----------
def band(f, pxx, lo, hi):
    m = (f >= lo) & (f < hi)
    return trapezoid(pxx[m], f[m])

def features(t, ibi, fr=None):
    v = np.isfinite(ibi)
    tt, x = t[v], ibi[v]
    if len(x) < 10:
        return None
    grid = np.arange(tt[0], tt[-1], 0.25)
    if len(grid) < 16:
        return None
    xi = detrend(np.interp(grid, tt, x))
    f, pxx = welch(xi, fs=4, window="hann", nperseg=len(xi))
    hf = band(f, pxx, 0.15, 0.40)
    out = {"mean_ibi": x.mean(),
           "ibi_slope": np.polyfit(tt, x, 1)[0],
           "rsa_lnhf": np.log(hf + 1e-12)}
    if args.rsa_resp != "none":
        if fr is None or not np.isfinite(fr):
            rsa_r = np.nan
        else:
            lo = max(fr - args.rsa_half_bw, 0.05)   # jangan sampai masuk ke band LF
            rsa_r = np.log(band(f, pxx, lo, fr + args.rsa_half_bw) + 1e-12)
        out["rsa_lnhf_resp" if args.rsa_resp == "add" else "rsa_lnhf"] = rsa_r
    return out

def resp_freq(s, t0, win):
    """Frekuensi napas dominan (Hz) pada jendela [t0, t0+win) dari sinyal RESP."""
    seg = resp[s][int(t0 * FR): int((t0 + win) * FR)]
    if len(seg) < 0.9 * win * FR:
        return np.nan
    seg = detrend(seg)
    f, p = welch(seg, fs=FR, window="hann", nperseg=len(seg), nfft=4 * len(seg))
    m = (f >= RESP_LO) & (f <= RESP_HI)
    return float(f[m][np.argmax(p[m])])

def build(win, step):
    rows = []
    for s in SUBJECTS:
        bt, ibi = beats[s]
        lab = labs[s]
        ch = np.flatnonzero(np.diff(lab) != 0) + 1
        starts, ends = np.r_[0, ch], np.r_[ch, len(lab)]
        for a, b in zip(starts, ends):
            L = int(lab[a])
            if L not in LABEL_ENC:
                continue
            t0, t_end = a / FS, b / FS
            while t0 + win <= t_end:
                m = (bt >= t0) & (bt < t0 + win)
                fin = np.isfinite(ibi[m])
                if fin.sum() >= args.min_beats * win and fin.mean() >= args.min_frac:
                    fr = resp_freq(s, t0, win) if args.rsa_resp != "none" else None
                    ft = features(bt[m], ibi[m], fr)
                    extra = {"resp_hz": fr} if args.rsa_resp != "none" else {}
                    if ft is not None:
                        rows.append({"subject": s, "label": LABEL_ENC[L], "cls": CLS_ENC[L], "orig": L,
                                     "is_base": L == 1, "t": t0, "vfrac": float(fin.mean()), **ft, **extra})
                t0 += step
    return pd.DataFrame(rows).sort_values(["subject", "t"]).reset_index(drop=True)

def apply_norm(df, win):
    ref_out = []
    if args.norm == "none":
        res = df.copy()
    else:
        out = []
        for s, sub in df.groupby("subject"):
            z = sub.copy()
            if args.norm == "subj":
                mu, sd = sub[FEATS].mean(), sub[FEATS].std() + 1e-9
            elif args.norm in ("baseline", "baseline-x"):
                ref = sub[sub["is_base"]]
                if len(ref) < 3:
                    print(f"  [skip] subjek {s}: jendela baseline hanya {len(ref)} (< 3)")
                    continue
                mu, sd = ref[FEATS].mean(), ref[FEATS].std() + 1e-9
            else:  # calib / calib-s / calib-mad
                if len(sub) <= args.warm:
                    print(f"  [skip] subjek {s}: jendela hanya {len(sub)} (<= warm {args.warm})")
                    continue
                w0 = sub[FEATS].iloc[:args.warm]
                w0s = w0.iloc[::max(win // args.step, 1)] if args.nonoverlap else w0
                if args.norm == "calib-mad":
                    mu = w0s.median()
                    sd = 1.4826 * (w0s - mu).abs().median() + 1e-9
                else:
                    mu = w0s.mean()
                    sd = (w0s.std() + 1e-9) if args.norm == "calib-s" else 1.0
            z[FEATS] = (sub[FEATS] - mu) / sd
            for k in CTX:
                for f in FEATS:
                    z[f"{f}_m{k}"] = z[f].rolling(k, min_periods=1).mean()
            if args.norm == "baseline-x":                       
                ref_out.append(z[z["is_base"]])
                z = z[~z["is_base"]]
            if args.norm in ("calib", "calib-s", "calib-mad"):
                cut = args.warm + max(win // args.step - 1, 0)  # acuan + jendela yang tumpang tindih dengannya
                ref_out.append(z.iloc[:cut])
                z = z.iloc[cut:]
            out.append(z)
        res = pd.concat(out, ignore_index=True)
    ref = pd.concat(ref_out, ignore_index=True) if ref_out else pd.DataFrame(columns=res.columns)
    if args.ztf == "signlog" and args.norm != "none":
        res[XF] = np.sign(res[XF]) * np.log1p(np.abs(res[XF]))
        if len(ref):
            ref[XF] = np.sign(ref[XF]) * np.log1p(np.abs(ref[XF]))
    if len(ref):
        ref = ref[np.isfinite(ref[FEATS].to_numpy().astype(float)).all(axis=1)]
    bad = ~np.isfinite(res[FEATS].to_numpy()).all(axis=1)
    if bad.any():
        print(f"  [drop] {int(bad.sum())} baris NaN/inf:", res[bad].groupby("subject").size().to_dict())
        res = res[~bad]
    c = res.groupby("subject")["label"].agg(n1="sum", n="size")
    ok = c[(c.n1 >= args.min_class) & (c.n - c.n1 >= args.min_class)].index
    dropped = sorted(set(c.index) - set(ok))
    if dropped:
        print("  [drop] subjek satu-kelas:", dropped)
    return res[res["subject"].isin(ok)].reset_index(drop=True), ref[ref["subject"].isin(ok)].reset_index(drop=True)

# ---------- 3) model ----------
models = {
    "LogReg": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
    "SVM":    lambda: make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced")),
    "RF":     lambda: RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=30,
                         max_features="sqrt", class_weight="balanced_subsample", n_jobs=1, random_state=0),
}
GRIDS = {
    "LogReg": {"logisticregression__C": [0.01, 0.1, 1, 10, 100]},
    "SVM": {"svc__C": [0.1, 1, 10, 100], "svc__gamma": [0.003, 0.01, 0.03, 0.1]},
}
try:
    from xgboost import XGBClassifier
    models["XGB"] = lambda: XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05,
                                          subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                                          verbosity=0, n_jobs=1)
except ImportError:
    print("xgboost tidak terpasang, dilewati")
models["LDA"] = lambda: make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", priors=[0.5, 0.5]))
models["kNN"] = lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15))
models["NB"]  = lambda: GaussianNB(priors=[0.5, 0.5])
GRIDS["LDA"] = {"lineardiscriminantanalysis__shrinkage": [None, "auto", 0.1, 0.3, 0.5, 0.7]}
GRIDS["kNN"] = {"kneighborsclassifier__n_neighbors": [5, 11, 15, 25, 41, 61],
                "kneighborsclassifier__weights": ["uniform", "distance"]}
GRIDS["NB"]  = {"var_smoothing": [1e-9, 1e-6, 1e-3, 1e-2, 1e-1, 1.0]}

from sklearn.base import BaseEstimator, ClassifierMixin

base_models = dict(models)

class Collapse(ClassifierMixin, BaseEstimator):
    """Latih 3 kelas (baseline/amusement/stress), prediksi digabung ke biner."""
    def __init__(self, name="LogReg"):
        self.name = name

    def fit(self, X, y3):
        self.classes_ = np.array([0, 1])
        y3 = np.asarray(y3).astype(int)
        n = np.bincount(y3, minlength=3).astype(float)
        w = (np.array([0.25, 0.25, 0.5]) / np.maximum(n, 1))[y3]
        w = w * len(y3) / w.sum()
        m = base_models[self.name]()
        if hasattr(m, "steps"):
            last = m.steps[-1][0]
            m.set_params(**{last + "__class_weight": None})
            m.fit(X, y3, **{last + "__sample_weight": w})
        else:
            if "class_weight" in m.get_params():
                m.set_params(class_weight=None)
            m.fit(X, y3, sample_weight=w)
        self.model_ = m
        return self

    def predict(self, X):
        return (self.model_.predict(X) == 2).astype(int)

if args.multiclass:
    for _n in ("LDA", "kNN", "NB"):
        models.pop(_n, None)
    for _n in list(models):
        models[_n] = (lambda n=_n: Collapse(n))

def fit_model(name, Xtr, ytr, gtr, n_jobs=1):
    clf, best = models[name](), None
    if name == "XGB" and not args.multiclass:
        w = np.where(ytr == 1, (ytr == 0).sum() / max((ytr == 1).sum(), 1), 1.0)
        clf.fit(Xtr, ytr, sample_weight=w)
    elif args.tune and name in GRIDS:
        clf = GridSearchCV(clf, GRIDS[name], scoring="balanced_accuracy",
                           cv=GroupKFold(n_splits=5), n_jobs=n_jobs)
        clf.fit(Xtr, ytr, groups=gtr)
        best = str(clf.best_params_)
    else:
        clf.fit(Xtr, ytr)
    return clf, best

def get_importance(clf, Xte, yte):
    if hasattr(clf, "best_estimator_"):
        clf = clf.best_estimator_
    last = clf[-1] if hasattr(clf, "steps") else clf
    signed = None
    if hasattr(last, "coef_"):
        signed = np.asarray(last.coef_[0], dtype=float).copy()
        v, method = np.abs(signed), "abs_coef"
    elif hasattr(last, "feature_importances_"):
        v, method = last.feature_importances_, "tree_importance"
    else:
        v = permutation_importance(clf, Xte, yte, scoring="balanced_accuracy",
                                   n_repeats=5, random_state=0, n_jobs=1).importances_mean
        v, method = np.clip(v, 0, None), "permutation"
    s = v.sum()
    return (v / s if s > 0 else v), method, signed

def get_shap(clf, Xtr, Xte, max_te=200):
    """(mean |SHAP| ternormalisasi, korelasi nilai fitur vs SHAP) per fitur, di data subjek uji."""
    import shap
    if hasattr(clf, "best_estimator_"):
        clf = clf.best_estimator_
    if isinstance(clf, Collapse):          # mode --multiclass dilewati
        return None
    if hasattr(clf, "predict_proba"):
        f = lambda d: clf.predict_proba(d)[:, 1]
    else:
        f = clf.decision_function
    bg = shap.sample(Xtr, 100, random_state=0)
    idx = np.linspace(0, len(Xte) - 1, min(max_te, len(Xte))).astype(int)
    Xs = Xte[idx]
    sv = shap.KernelExplainer(f, bg).shap_values(Xs, silent=True)
    sv = np.asarray(sv).reshape(len(idx), -1)          # (n_sampel, n_fitur)
    mag = np.abs(sv).mean(axis=0)
    dirn = np.array([
        np.corrcoef(Xs[:, j], sv[:, j])[0, 1]
        if Xs[:, j].std() > 0 and sv[:, j].std() > 0 else np.nan
        for j in range(sv.shape[1])
    ])
    return (mag / mag.sum() if mag.sum() > 0 else mag), dirn

def run_fold(name, X, y, g, s, Xr=None, yr=None, gr=None, y3=None):
    te = g == s
    Xtr, ytr, gtr = X[~te], (y3 if args.multiclass else y)[~te], g[~te]
    if Xr is not None and len(Xr):
        m = gr != s
        Xtr, ytr, gtr = np.vstack([Xtr, Xr[m]]), np.r_[ytr, yr[m]], np.r_[gtr, gr[m]]
    clf, best = fit_model(name, Xtr, ytr, gtr)
    pr = clf.predict(X[te])
    btr = balanced_accuracy_score(y[~te], clf.predict(X[~te]))
    imp, method, sg= get_importance(clf, X[te], y[te])
    sh = get_shap(clf, Xtr, X[te]) if args.shap else None
    return (s, pr, balanced_accuracy_score(y[te], pr), f1_score(y[te], pr, average="macro"),
            imp, method, best, btr, sh, sg)
def class_stats(df, win):
    """Statistik arah fitur dasar per kelas pada jendela yang dipakai (setelah normalisasi).

    Keluaran:
      class_means_{win}s_{TAG}.csv   rata-rata skor-z per kelas (rata-rata dari rata-rata per subjek),
                                     selisih stres - tidak stres, SD antarsubjek, jumlah subjek searah
      feature_corr_{win}s_{TAG}.csv  korelasi antarfitur dasar pada jendela yang dipakai
      stress_thirds_{win}s_{TAG}.csv rata-rata fitur pada sepertiga awal/tengah/akhir blok stres
    """
    pm = df.groupby(["subject", "label"])[FEATS].mean().unstack("label")   # rata-rata per subjek per kelas
    rows = []
    for f in FEATS:
        m0, m1 = pm[f][0], pm[f][1]
        d = (m1 - m0).dropna()                       # selisih per subjek (stres - tidak stres)
        sgn = np.sign(d.mean())
        rows.append({"window": win, "norm": TAG, "feature": f,
                     "mean_label0": m0.mean(), "mean_label1": m1.mean(),
                     "diff_mean": d.mean(), "diff_sd": d.std(),
                     "n_subj": int(len(d)), "n_same_dir": int((np.sign(d) == sgn).sum()),
                     "direction": "naik" if sgn > 0 else "turun"})
    cm = pd.DataFrame(rows)
    cm.to_csv(out_dir / f"class_means_{win}s_{TAG}.csv", index=False)

    corr = df[FEATS].corr()
    corr.to_csv(out_dir / f"feature_corr_{win}s_{TAG}.csv")

    st = df[df["label"] == 1].copy()                 # df sudah terurut per subjek lalu waktu
    st["pos"] = st.groupby("subject").cumcount()
    st["frac"] = st["pos"] / st.groupby("subject")["pos"].transform("size")
    st["bagian"] = pd.cut(st["frac"], [-0.01, 1 / 3, 2 / 3, 1.0], labels=["awal", "tengah", "akhir"])
    th = st.groupby("bagian", observed=True)[FEATS].mean()
    th.to_csv(out_dir / f"stress_thirds_{win}s_{TAG}.csv")

    print(f"\n  [class_stats] rata-rata skor-z per kelas (0 = tidak stres, 1 = stres), window {win}s:")
    print(cm[["feature", "mean_label0", "mean_label1", "diff_mean", "diff_sd", "n_same_dir", "n_subj", "direction"]]
          .round(3).to_string(index=False))
    print("  korelasi antarfitur dasar:\n", corr.round(2).to_string())
    print("  rata-rata fitur per sepertiga blok stres:\n", th.round(3).to_string())
# ---------- LOSO ----------
summary, importance_rows, fold_rows, count_rows, cond_rows, shap_rows, group_rows   = [], [], [], [], [], [], []
for win in [int(w) for w in args.windows.split(",")]:
    df_all = build(win, args.step)
    df, df_ref = apply_norm(df_all, win)
    print(f"\n=== Window {win}s ({TAG}): total jendela dibangun = {len(df_all)}")
    df_all.to_csv(out_dir / f"features_{win}s{SFX}.csv", index=False)
    if args.rsa_resp != "none":
        print(f"    resp_hz: {int(df_all['resp_hz'].notna().sum())}/{len(df_all)} jendela punya frekuensi napas")
        print("    frekuensi napas per label (0 = tidak stres, 1 = stres):")
        print(df_all.groupby("label")["resp_hz"].agg(mean="mean", sd="std").round(3).to_string())
        print("    porsi jendela dengan napas > 0.40 Hz (di luar band klasik):",
              (df_all["resp_hz"] > 0.40).groupby(df_all["label"]).mean().round(3).to_dict())
    raw = df_all.groupby("subject").size()
    used = df.groupby("subject").size()
    pos = df.groupby("subject")["label"].sum()
    for s in raw.index:
        u = int(used.get(s, 0))
        count_rows.append({"window": win, "subject": s, "n_built": int(raw[s]), "n_used": u,
                           "n_label0": u - int(pos.get(s, 0)), "n_label1": int(pos.get(s, 0))})
    print(f"    dipakai: {len(df)} jendela, {df['subject'].nunique()} subjek, "
          f"label {df['label'].value_counts().to_dict()}")
    class_stats(df, win)
    X, y, g = df[XF].to_numpy(), df["label"].to_numpy(), df["subject"].to_numpy()
    subjects = np.unique(g)
    REF = ((df_ref[FEATS].to_numpy().astype(float), df_ref["label"].to_numpy().astype(int), df_ref["subject"].to_numpy().astype(int))
           if args.train_ref and len(df_ref) else (None, None, None))
    if args.train_ref:
        print(f"    + data latih tambahan dari jendela acuan: {0 if REF[0] is None else len(REF[0])}")
    orig = df["orig"].to_numpy()
    y3 = df["cls"].to_numpy().astype(int)
    for name in models:
        res = Parallel(n_jobs=args.jobs)(delayed(run_fold)(name, X, y, g, s, *REF, y3=y3) for s in subjects)
        ba, f1s, imps, bests, trs, shaps, signs = [], [], [], [], [], [], []
        pred_all = np.zeros(len(df), int)
        method = ""
        start = len(fold_rows)
        for s, pr, b, f, im, mth, bp, btr, sh, sg in res:
            if sg is not None:
                signs.append(sg)
            if sh is not None:
                shaps.append(sh)
            trs.append(btr); ba.append(b); f1s.append(f); imps.append(im); method = mth
            pred_all[g == s] = pr
            if bp:
                bests.append(bp)
            fold_rows.append({"window": win, "norm": TAG, "model": name, "subject": int(s),
                              "n_train": int((g != s).sum()), "n_test": int((g == s).sum()),
                              "BA_train": btr, "BA_test": b, "F1_test": f,
                              "gap": btr - b, "best_params": bp or ""})
        if args.per_fold:
            print(f"  {name} per fold:")
            print(f"    {'subj':>4} {'n_te':>5} {'BA_tr':>6} {'BA_te':>6} {'gap':>6}")
            for r in fold_rows[start:]:
                print(f"    {r['subject']:>4} {r['n_test']:>5} {r['BA_train']:>6.3f} "
                      f"{r['BA_test']:>6.3f} {r['gap']:>6.3f}")
        for o, nm in ((1, "baseline"), (3, "amusement"), (2, "stress")):
            ps = [(pred_all[(g == s) & (orig == o)] == y[(g == s) & (orig == o)]).mean()
                  for s in subjects if ((g == s) & (orig == o)).any()]
            n_o = int((orig == o).sum())
            cond_rows.append({"window": win, "norm": TAG, "model": name, "kondisi": nm,
                              "n_windows": n_o, "acc_mean": np.mean(ps), "acc_std": np.std(ps)})
            print(f"  {name} kondisi {nm:9s}: acc {np.mean(ps):.3f} ± {np.std(ps):.3f} (n={n_o})")
        for K in (5, 10, 20):
            sm_ba = []
            for s in subjects:
                m_ = g == s
                p_ = pd.Series(pred_all[m_]).rolling(K, min_periods=1).mean().to_numpy() >= 0.5
                sm_ba.append(balanced_accuracy_score(y[m_], p_.astype(int)))
            print(f"  {name} smooth K={K}: BA {np.mean(sm_ba):.3f} ± {np.std(sm_ba):.3f}")
        pl = {}
        if args.per_label:
            for c in (0, 1):
                ps = [(pred_all[(g == s) & (y == c)] == c).mean()
                      for s in subjects if ((g == s) & (y == c)).any()]
                pl[f"acc_label{c}_mean"] = np.mean(ps)
                pl[f"acc_label{c}_std"] = np.std(ps)
                pl[f"acc_label{c}_pooled"] = (pred_all[y == c] == c).mean()
        imps = np.vstack(imps)
        imp_mean, imp_std = imps.mean(axis=0), imps.std(axis=0)
        ranks = (-imp_mean).argsort().argsort() + 1
        row = {"window": win, "norm": TAG, "model": name,
               "BA_train_mean": np.mean(trs), "gap": np.mean(trs) - np.mean(ba),
               "BA_test_mean": np.mean(ba), "BA_std": np.std(ba), "F1macro_mean": np.mean(f1s),
               "BA_pooled": balanced_accuracy_score(y, pred_all),
               "best_params": str(Counter(bests).most_common(3)) if bests else ""}
        row.update(pl)
        summary.append(row)
        if signs:
            sg = np.vstack(signs)
            if name == "LogReg":
                pd.DataFrame(sg, columns=XF).assign(subject=[int(s) for s in subjects], window=win).to_csv(out_dir / f"logreg_coef_per_fold_{win}s_{TAG}.csv", index=False)
            c_mean, c_std = sg.mean(axis=0), sg.std(axis=0)
            cons = (np.sign(sg) == np.sign(c_mean)).mean(axis=0)
        else:
            c_mean = c_std = cons = np.full(len(XF), np.nan)

        for j, fn in enumerate(XF):
            importance_rows.append({"window": win, "norm": TAG, "model": name, "feature": fn,
                            "imp_mean": imp_mean[j], "imp_std": imp_std[j],
                            "rank": int(ranks[j]), "method": method,
                            "coef_mean": c_mean[j], "coef_std": c_std[j],
                            "sign_consistency": cons[j]})        
        # agregasi per fitur dasar: fitur dasar + pasangan rata-rata kausalnya, dijumlahkan per lipatan
        grp = {fb: [XF.index(fb)] + [XF.index(f"{fb}_m{k}") for k in CTX] for fb in FEATS}
        gi = np.column_stack([imps[:, ix].sum(axis=1) for ix in grp.values()])   # (lipatan, 3)
        gi_m, gi_s = gi.mean(axis=0), gi.std(axis=0)
        g_rank = (-gi_m).argsort().argsort() + 1
        if signs:
            gc = np.column_stack([sg[:, ix].sum(axis=1) for ix in grp.values()])
            gc_m, gc_s = gc.mean(axis=0), gc.std(axis=0)
            gc_cons = (np.sign(gc) == np.sign(gc_m)).mean(axis=0)
        else:
            gc_m = gc_s = gc_cons = np.full(len(FEATS), np.nan)
        for j, fb in enumerate(FEATS):
            group_rows.append({"window": win, "norm": TAG, "model": name, "feature": fb,
                               "imp_mean": gi_m[j], "imp_std": gi_s[j], "rank": int(g_rank[j]),
                               "method": method,
                               "coef_sum_mean": gc_m[j], "coef_sum_std": gc_s[j],
                               "sign_consistency": gc_cons[j]})
        if shaps:
            mags = np.vstack([a for a, _ in shaps])
            dirs = np.vstack([b for _, b in shaps])
            sh_m, sh_s = mags.mean(axis=0), mags.std(axis=0)
            d_m = np.nanmean(dirs, axis=0)
            d_s = np.nanstd(dirs, axis=0)
            d_cons = np.nanmean(np.sign(dirs) == np.sign(d_m), axis=0)   # konsistensi tanda antar fold
            rk = (-sh_m).argsort().argsort() + 1
            for j, fn in enumerate(XF):
                shap_rows.append({"window": win, "norm": TAG, "model": name, "feature": fn,
                          "shap_mean": sh_m[j], "shap_std": sh_s[j], "rank": int(rk[j]),
                          "shap_dir": d_m[j], "shap_dir_std": d_s[j],
                          "shap_dir_consistency": d_cons[j]})
            print("   SHAP:", ", ".join(f"{fn}={sh_m[j]:.2f}({d_m[j]:+.2f})" for j, fn in enumerate(XF)))
        print(f"{name:7s} BA {np.mean(ba):.3f} ± {np.std(ba):.3f} | F1 {np.mean(f1s):.3f} "
              f"| pooled BA {row['BA_pooled']:.3f} | gap {row['gap']:.3f}")
        if bests:
            print("   param terpilih:", row["best_params"])
        if name in args.save_model.split(","):
            clf, best = fit_model(name, X, y3 if args.multiclass else y, g)
            dump({"model": clf, "feats": XF, "norm": TAG, "win": win, "params": best},
                 out_dir / f"model_{name}_{win}s.joblib")
            print(f"   model tersimpan: model_{name}_{win}s.joblib")
# ---------- output ----------
sm = pd.DataFrame(summary)
sm.to_csv(out_dir / f"summary_{TAG}.csv", index=False)
fold_df = pd.DataFrame(fold_rows)
fold_df.to_csv(out_dir / f"loso_per_fold_{TAG}.csv", index=False)
pd.DataFrame(group_rows).to_csv(out_dir / f"feature_importance_grouped_{TAG}.csv", index=False)
pd.DataFrame(cond_rows).to_csv(out_dir / f"per_condition_{TAG}.csv", index=False)
pd.DataFrame(importance_rows).to_csv(out_dir / f"feature_importance_{TAG}.csv", index=False)
if shap_rows:
    pd.DataFrame(shap_rows).to_csv(out_dir / f"shap_{TAG}.csv", index=False)
cnt = pd.DataFrame(count_rows)
cnt.to_csv(out_dir / f"windows_per_subject_{TAG}.csv", index=False)
print("\nJumlah jendela dipakai per subjek:")
print(cnt.pivot(index="subject", columns="window", values="n_used").to_string())
if args.per_label:
    cols = ["window", "model", "BA_test_mean", "acc_label0_mean", "acc_label0_std", "acc_label0_pooled",
            "acc_label1_mean", "acc_label1_std", "acc_label1_pooled"]
    print("\nAkurasi per label (0 = baseline/amusement, 1 = stress):")
    print(sm[cols].round(3).to_string(index=False))
print("\nTersimpan di", out_dir)
