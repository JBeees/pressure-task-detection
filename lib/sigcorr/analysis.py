"""One session end-to-end: radar vs Polar H10.

Writes to ``<session>/sigcorr/``:

    diagnostics.csv     per radar channel: R-locked ensemble z / p, PLV vs its
                        surrogate threshold, cardiac-line ratio, spectral HR error
    ibi_agreement.csv   per radar method: coverage, sensitivity, lag, IBI
                        Bland-Altman, MAE/RMSE, Pearson r
    hrv_metrics.csv     meanNN, meanHR, SDNN, RMSSD, pNN50: radar vs ECG
    sqi_sweep.csv       new method at several SQI thresholds (coverage vs error)
    hr_tracking.csv     per frame: ECG HR, radar tracked HR, SQI
    summary.json        everything above + verdict
    *.png               ensemble.png, hr_tracking.png, spectrogram.png,
                        tachogram.png, bland_altman.png, hrv_bars.png
"""
import csv
import json
import os

import numpy as np

from hrv import dsp
from hrv.compare import compare, ibi_series
from hrv.pipeline import Config, _after, detect_radar, extract_radar
from hrv.session import (RADAR_VITALS, Beats, analysis_start, load_h10_ecg,
                         load_h10_rr, load_radar, read_csv, session_start)

from . import correlation as C
from . import radar_hrv as RH

HRV_KEYS = ("meanNN", "meanHR", "SDNN", "RMSSD", "pNN50")
LAG_RANGE = (-0.2, 1.0)            # mechanical event trails R; small slack for clock fit
SQI_SWEEP = (0.0, 0.15, 0.25, 0.35, 0.45)

# Verdict thresholds (same spirit as HRV/hrv/verdict.py)
OK = dict(coverage=90, mae=20, hrv_rel=0.10)
LIMITED = dict(coverage=70, mae=40, hrv_rel=0.25)


def _num(v):
    if v is None:
        return ""
    if isinstance(v, (float, np.floating)):
        return "" if not np.isfinite(v) else "%.4f" % v
    return v


def _write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow([_num(v) for v in r])


def _outside(t, intervals):
    keep = np.ones(len(t), bool)
    for a, b in intervals:
        keep &= ~((t >= a) & (t <= b))
    return keep


def diagnostics(signals, ref, skip, new_info, motion=()):
    """Correlation tests per radar channel (raw cardiac band and, for the
    channels the new method ran on, after respiration cancellation)."""
    rows, ens_curves = [], {}
    variants = {
        "total_bpf": signals["total"].x,
        "heart_bpf": signals["heart"].x,
    }
    for ch, inf in new_info.items():
        if ch == "total":
            variants[ch + "_resp_cancelled"] = inf["clean"]
    for name, x in variants.items():
        sig = signals["total"]
        t, fs = sig.t, sig.fs
        y = dsp.bandpass(x - np.mean(x), fs, (0.7, 3.0))
        m = t >= skip
        # motion spans are left out: R peaks within 1 s of them, samples inside them
        pad = [(a - 1.0, b + 1.0) for a, b in motion]
        r_ok = ref.t[_outside(ref.t, pad)]
        ens = C.ensemble_average(t[m], y[m], r_ok)
        pl = C.phase_locking(t[m], y[m], ref.t, keep=_outside(t[m], motion))
        sh = C.spectral_hr(t[m], y[m], fs, ref.t)
        line = C.coherence_at_hr(y[m], fs, ref.t, t[m])
        ens_curves[name] = ens
        rows.append({
            "signal": name,
            "ensemble_z": ens.get("z"), "ensemble_p": ens.get("p_value"),
            "beat_consistency_r": ens.get("beat_consistency"),
            "ensemble_peak_lag_s": ens.get("peak_lag_s"),
            "plv": pl.get("plv"), "plv_null_p95": pl.get("null_p95"), "plv_p": pl.get("p_value"),
            "pct_windows_locked": pl.get("pct_windows_locked"),
            "cardiac_line_ratio": line,
            "spectral_hr_mae_bpm": sh["mae_bpm"], "spectral_hr_within5_pct": sh["pct_within_5bpm"],
        })
    return rows, ens_curves


def _rel(a, b):
    return abs(a - b) / max(abs(b), 1e-9)


def verdict(res):
    """Classify the best radar method. HRV error is relative, min 3 ms."""
    def level(r):
        if "error" in r or r["agreement"].get("n_pairs", 0) < 3:
            return "fail"
        a, ht, hr = r["agreement"], r["hrv_test"], r["hrv_ref"]
        e_sd = abs(ht["SDNN"] - hr["SDNN"])
        e_rm = abs(ht["RMSSD"] - hr["RMSSD"])
        for name, th in (("ok", OK), ("limited", LIMITED)):
            tol_sd = max(th["hrv_rel"] * hr["SDNN"], 3 if name == "ok" else 6)
            tol_rm = max(th["hrv_rel"] * hr["RMSSD"], 3 if name == "ok" else 6)
            if (r["coverage_pct"] >= th["coverage"] and a["mae_ms"] <= th["mae"]
                    and e_sd <= tol_sd and e_rm <= tol_rm):
                return name
        return "fail"
    levels = {k: level(r) for k, r in res.items()}
    order = {"ok": 0, "limited": 1, "fail": 2}
    best = min(res, key=lambda k: (order[levels[k]],
                                   res[k].get("agreement", {}).get("mae_ms", 1e9)
                                   if "error" not in res[k] else 1e9))
    return {"levels": levels, "best_method": best, "best_level": levels[best]}


def run_session(session_dir, out_dir=None, cfg=None, plots=True, skip_s=None,
                exclude_bin_switches=False):
    cfg = cfg or RH.RadarHRVConfig()
    out_dir = out_dir or os.path.join(session_dir, "sigcorr")
    os.makedirs(out_dir, exist_ok=True)
    t_start = session_start(session_dir)
    skip = skip_s if skip_s is not None else analysis_start(session_dir, t_start)

    ecg, ecg_info = load_h10_ecg(session_dir, t_start)
    ref_all = Beats(t=ecg.t[0] + dsp.pan_tompkins(ecg.x, ecg.fs), gaps=ecg.gaps)
    # Reference NN intervals: a missed/extra R peak (e.g. during a cough)
    # makes one interval ~2x off, which alone can triple RMSSD. Standard HRV
    # practice: drop intervals >20 % from their local median (ECG-only).
    ref_all = Beats(t=ref_all.t, gaps=ref_all.gaps,
                    bad=RH.artifact_flags(ref_all.t, 0.20))
    ref = _after(ref_all, skip)
    signals, radar_info = load_radar(session_dir, t_start)

    # --- radar beat sources ------------------------------------------------
    sources, new_info = {}, {}
    for ch in ("total", "heart"):
        beats, inf = RH.radar_beats(signals[ch], cfg, cancel_resp=(ch == "total"))
        sources["new_" + ch] = beats
        new_info[ch] = inf
    # Motion (cough, shifting) seen by the radar is excluded for every source
    # and for the ECG reference alike, so all are scored on the same clean span.
    motion = list(new_info["total"]["motion"])
    if exclude_bin_switches:      # off by default: on R01 it removed 196 s and the
        motion = _merge(motion + _bin_switches(session_dir, t_start))   # cardiac evidence with it
    ref = Beats(t=ref.t, gaps=list(ref.gaps) + motion, bad=ref.bad)
    hcfg = Config()
    waves, _ = extract_radar(signals, hcfg)
    old = detect_radar(waves, list(signals["total"].gaps) + motion, hcfg)
    sources["old_bpf"] = old["bpf"]
    sources["old_sensor"] = old["sensor"]
    try:
        sources["h10_rr"] = load_h10_rr(session_dir, t_start)
    except (FileNotFoundError, KeyError):
        pass
    sources = {k: _after(b, skip) for k, b in sources.items()}

    results = {}
    sources = {k: (Beats(t=b.t, gaps=list(b.gaps) + motion, bad=b.bad) if k == "h10_rr" else b)
               for k, b in sources.items()}
    for name, b in sources.items():
        lag_range = (0.0, 3.0) if name == "h10_rr" else LAG_RANGE
        results[name] = compare(ref, b, 0.15, "none", lag_range_s=lag_range)

    sweep = []
    for ch in ("total", "heart"):
        for thr in SQI_SWEEP:
            b = _after(RH.with_sqi(sources["new_" + ch], new_info[ch], thr), skip)
            r = compare(ref, b, 0.15, "none", lag_range_s=LAG_RANGE)
            if "error" in r:
                continue
            sweep.append([ch, thr, r["coverage_pct"], r["agreement"].get("mae_ms"),
                          r["hrv_test"]["SDNN"], r["hrv_ref"]["SDNN"],
                          r["hrv_test"]["RMSSD"], r["hrv_ref"]["RMSSD"]])

    diag_rows, ens_curves = diagnostics(signals, ref, skip, new_info, motion)

    # HR tracking per frame
    hr_rows = []
    hr_track = {}
    for ch, inf in new_info.items():
        tf = inf["t_frames"]
        ecg_hr = C.ecg_hr_at(tf, ref.t)
        m = (tf >= skip) & np.isfinite(ecg_hr)
        err = 60 * inf["f_track"][m] - ecg_hr[m]
        hr_track[ch] = {"mae_bpm": float(np.mean(np.abs(err))) if m.any() else np.nan,
                        "within5_pct": float(100 * np.mean(np.abs(err) <= 5)) if m.any() else np.nan,
                        "median_sqi": float(np.median(inf["sqi"][tf >= skip])) if (tf >= skip).any() else np.nan}
        for t, f, q, e in zip(tf[m], inf["f_track"][m], inf["sqi"][m], ecg_hr[m]):
            hr_rows.append([ch, t, e, 60 * f, q])

    module = _module_vitals(session_dir, t_start, skip, ref)

    # --- tables ------------------------------------------------------------
    _write_csv(os.path.join(out_dir, "diagnostics.csv"), list(diag_rows[0].keys()),
               [list(r.values()) for r in diag_rows])
    cols = ["n_pairs", "bias_ms", "sd_ms", "loa_low_ms", "loa_high_ms", "mae_ms", "rmse_ms", "pearson_r"]
    _write_csv(os.path.join(out_dir, "ibi_agreement.csv"),
               ["source", "coverage_pct", "sensitivity_pct", "ppv_pct", "lag_s"] + cols,
               [[k, r["coverage_pct"], r["sensitivity_pct"], r["ppv_pct"], r["lag_s"]]
                + [r["agreement"].get(c) for c in cols]
                for k, r in results.items() if "error" not in r])
    _write_csv(os.path.join(out_dir, "hrv_metrics.csv"),
               ["source"] + ["radar_" + k for k in HRV_KEYS] + ["ecg_" + k for k in HRV_KEYS],
               [[k] + [r["hrv_test"][h] for h in HRV_KEYS] + [r["hrv_ref"][h] for h in HRV_KEYS]
                for k, r in results.items() if "error" not in r])
    _write_csv(os.path.join(out_dir, "sqi_sweep.csv"),
               ["channel", "sqi_min", "coverage_pct", "mae_ms", "radar_SDNN", "ecg_SDNN",
                "radar_RMSSD", "ecg_RMSSD"], sweep)
    _write_csv(os.path.join(out_dir, "hr_tracking.csv"),
               ["channel", "t_s", "ecg_bpm", "radar_bpm", "sqi"], hr_rows)

    radar_res = {k: v for k, v in results.items() if k != "h10_rr"}
    summary = {
        "session": os.path.abspath(session_dir),
        "skip_s": skip,
        "ecg": dict(ecg_info, r_peaks=int(len(ref.t)),
                    mean_hr_bpm=float(60 / np.median(np.diff(ref.t)))),
        "radar": radar_info,
        "module_vitals": module,
        "motion_excluded": {"intervals_s": motion,
                            "seconds": float(sum(b - a for a, b in motion))},
        "config": cfg.__dict__,
        "diagnostics": diag_rows,
        "hr_tracking": hr_track,
        "results": {k: {kk: vv for kk, vv in r.items() if kk not in ("pairs", "shifted")}
                    for k, r in results.items()},
        "verdict": verdict(radar_res),
    }
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)

    if plots:
        from . import plots as P
        P.all_figures(out_dir, ref, signals, skip, ens_curves, new_info, results, module)
    return summary


def _bin_switches(session_dir, t_start, pad_s=2.0):
    """Times the module moved its target to another range bin (reported
    distance changes in 5.74 cm steps). The phase then comes from a
    different reflection point and is discontinuous, so +-``pad_s`` around
    every switch is excluded like motion. Radar-only information."""
    path = os.path.join(session_dir, RADAR_VITALS)
    if not os.path.exists(path):
        return []
    v = read_csv(path)
    if not len(v.get("host_t", [])):
        return []
    m = v["kind"] == "DI"
    t, cm = v["host_t"][m] - t_start, v["v2"][m].astype(float)
    sw = np.where(np.diff(cm) != 0)[0] + 1
    return [(float(t[i] - pad_s), float(t[i] + pad_s)) for i in sw]


def _merge(intervals):
    out = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def _module_vitals(session_dir, t_start, skip, ref):
    """The MR60BHA2's own HR/BR/distance after the warm-up, plus its HR error."""
    path = os.path.join(session_dir, RADAR_VITALS)
    out = {}
    if not os.path.exists(path):
        return out
    v = read_csv(path)
    if not len(v.get("host_t", [])):
        return out
    t = v["host_t"] - t_start
    m = t >= skip
    for kind, col, key in (("HR", "v1", "hr_bpm"), ("BR", "v1", "br_rpm"), ("DI", "v2", "distance_cm")):
        sel = m & (v["kind"] == kind)
        vals = v[col][sel].astype(float)
        good = vals > 0
        if good.any():
            out["median_" + key] = float(np.median(vals[good]))
        if kind == "HR" and good.any():
            tt = t[sel][good]
            e = C.ecg_hr_at(tt, ref.t)
            ok = np.isfinite(e)
            out["hr_t"] = tt.tolist()
            out["hr"] = vals[good].tolist()
            if ok.any():
                out["hr_mae_bpm"] = float(np.mean(np.abs(vals[good][ok] - e[ok])))
    return out
