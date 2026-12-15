"""Combine several analysed sessions (one per subject) into the paper's
Table 2 layout and pooled agreement statistics / figures."""
import csv
import os

import numpy as np

from .compare import agreement
from .pipeline import HRV_KEYS, SOURCES
from .session import load_meta, read_csv

TABLE_KEYS = ("SDNN", "RMSSD", "pNN50", "meanNN", "meanHR")


def _label(session_dir):
    meta = load_meta(session_dir)
    return str(meta.get("subject") or os.path.basename(os.path.normpath(session_dir)))


def summarize(session_dirs, out_dir, plots=True):
    os.makedirs(out_dir, exist_ok=True)
    labels = [_label(s) for s in session_dirs]

    # values[source][metric] -> list per subject; "ecg" holds the reference.
    values = {s: {k: [] for k in HRV_KEYS} for s in ("ecg",) + SOURCES}
    pooled = {s: ([], []) for s in SOURCES}
    rmse = {s: [] for s in SOURCES}
    for sd in session_dirs:
        res_dir = os.path.join(sd, "results")
        rows, d = {}, {}
        path = os.path.join(res_dir, "hrv_metrics.csv")
        if os.path.exists(path):
            d = read_csv(path)
            rows = {name: i for i, name in enumerate(np.atleast_1d(d.get("source", [])))}
        # Reference HRV: the span differs slightly per source; take the one
        # computed against the first radar method present.
        ref_row = next((rows[s] for s in SOURCES if s in rows), None)
        for k in HRV_KEYS:
            values["ecg"][k].append(d["ref_" + k][ref_row] if ref_row is not None else np.nan)
        for s in SOURCES:
            for k in HRV_KEYS:
                values[s][k].append(d[k][rows[s]] if s in rows else np.nan)
            p = os.path.join(res_dir, "ibi_pairs_%s.csv" % s)
            if os.path.exists(p):
                pr = read_csv(p)
                if len(pr.get("ref_ibi_ms", [])) > 2:
                    pooled[s][0].extend(pr["ref_ibi_ms"])
                    pooled[s][1].extend(pr["test_ibi_ms"])
                    rmse[s].append(float(np.sqrt(np.mean((pr["test_ibi_ms"] - pr["ref_ibi_ms"]) ** 2))))

    present = [s for s in SOURCES if not np.all(np.isnan(values[s]["SDNN"]))]

    # Table 2: values and absolute errors per subject, plus the mean error.
    with open(os.path.join(out_dir, "table2_hrv.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "row", "source"] + labels + ["mean"])
        for k in TABLE_KEYS:
            ref = np.array(values["ecg"][k], dtype=float)
            w.writerow([k, "value", "ecg"] + [_f(v) for v in ref] + [""])
            for s in present:
                w.writerow([k, "value", s] + [_f(v) for v in values[s][k]] + [""])
            for s in present:
                err = np.abs(np.array(values[s][k], dtype=float) - ref)
                w.writerow([k, "abs_error", s] + [_f(v) for v in err] + [_f(np.nanmean(err))])

    with open(os.path.join(out_dir, "ibi_agreement_pooled.csv"), "w", newline="") as f:
        cols = ["n_pairs", "bias_ms", "sd_ms", "loa_low_ms", "loa_high_ms", "mae_ms",
                "mre_pct", "rmse_ms", "pearson_r"]
        w = csv.writer(f)
        w.writerow(["source"] + cols + ["subjects", "rmse_per_subject_median_ms"])
        for s in present:
            r, t = np.array(pooled[s][0]) / 1000, np.array(pooled[s][1]) / 1000
            a = agreement(r, t)
            w.writerow([s] + [_f(a.get(c)) for c in cols]
                       + [len(rmse[s]), _f(np.median(rmse[s]) if rmse[s] else np.nan)])

    if plots:
        from . import plots as P
        P.bland_altman(out_dir, {s: pooled[s] for s in present}, "bland_altman_pooled.png",
                       "Pooled IBI agreement, %d subject(s)" % len(session_dirs))
        P.rmse_boxplot(out_dir, {s: rmse[s] for s in present})
    return out_dir


def _f(v):
    if v is None:
        return ""
    v = float(v)
    return "" if np.isnan(v) else "%.4f" % v
