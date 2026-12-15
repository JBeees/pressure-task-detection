#!/usr/bin/env python3
"""Analyse one recorded session (radar vs Polar H10), per protocol block.

    python analyze_session.py data/P01/P01_C1_duduk_diam_20261015-101500
    python analyze_session.py "data/*/*"          # every session (quotes: works on Windows too)

Writes <session>/analysis/:
  blocks.csv    per block: HR tracking error, IBI agreement (coverage, MAE,
                bias, LoA, r), HRV features radar vs ECG, radar breathing rate
  windows.csv   60 s windows (step 30 s) inside each block: the same features
                for radar and ECG (used by analyze_study.py and stress_detection.py)
  summary.json  session-level numbers + method info (PCA weights, frame rate)
  session.png   HR track vs ECG HR, and the two tachograms

The first SETTLE_S seconds of every block are skipped (posture/breathing
transitions after a cue).
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))

import studylib as SL                          # noqa: E402
from platform_io import expand_paths           # noqa: E402
from hrv.session import load_meta, session_start  # noqa: E402

SETTLE_S = 10.0
WIN_S, STEP_S = 60.0, 30.0


def _num(v):
    if v is None:
        return ""
    if isinstance(v, (float, np.floating)):
        return "" if not np.isfinite(v) else "%.5g" % v
    return v


def session_info(d):
    p = os.path.join(d, "session_info.json")
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    m = load_meta(d)
    return {"participant": m.get("subject", "?"), "condition": "?"}


def analyse(d, plots=True):
    info = session_info(d)
    t0 = session_start(d)
    events = SL.load_events(d, t0)
    blocks = SL.blocks_from_events(events)
    if not blocks:
        raise ValueError("no blocks in events.csv")
    t, A, C = SL.load_tiles(d, t0)
    fs_meas = len(t) / (t[-1] - t[0])
    r_peaks, ecg_info = SL.ecg_r_peaks(d, t0)
    beats, binfo = SL.radar_beats(t, A, C)
    ref_t, ref_ibi = SL.nn_intervals(r_peaks)
    rad_t, rad_ibi = SL.nn_intervals(beats)

    out = os.path.join(d, "analysis")
    os.makedirs(out, exist_ok=True)
    base = {"participant": info.get("participant"), "condition": info.get("condition"),
            "posture": info.get("posture")}
    block_rows, win_rows = [], []
    for name, b0, b1 in blocks:
        a0 = b0 + SETTLE_S
        if b1 - a0 < 15:
            continue
        hr_mae, hr_w5, hr_rad, hr_ecg = SL.track_hr_error(binfo, r_peaks, a0, b1)
        agr = SL.ibi_agreement(r_peaks, beats, a0, b1) or {}
        fr = SL.hrv_features(rad_t, rad_ibi, a0, b1, min_beats=15) or {}
        fe = SL.hrv_features(ref_t, ref_ibi, a0, b1, min_beats=15) or {}
        br = SL.breathing_rate(binfo["tg"], binfo["phases"], SL.COLLECTION_FS, a0, b1)
        row = dict(base, block=name, t0=a0, t1=b1, seconds=b1 - a0,
                   hr_track_mae_bpm=hr_mae, hr_track_within5_pct=hr_w5,
                   hr_radar_track=hr_rad, hr_ecg=hr_ecg, breath_rate_radar=br,
                   **{k: agr.get(k) for k in ("coverage_pct", "n_pairs", "mae_ms", "bias_ms", "loa_ms", "pearson_r")})
        for k in SL.FEATURES:
            row["radar_" + k] = fr.get(k)
            row["ecg_" + k] = fe.get(k)
        block_rows.append(row)
        w = a0
        while w + WIN_S <= b1 + 1e-9:
            fr = SL.hrv_features(rad_t, rad_ibi, w, w + WIN_S)
            fe = SL.hrv_features(ref_t, ref_ibi, w, w + WIN_S)
            if fr and fe:
                wr = dict(base, block=name, t0=w, t1=w + WIN_S,
                          breath_rate_radar=SL.breathing_rate(binfo["tg"], binfo["phases"],
                                                              SL.COLLECTION_FS, w, w + WIN_S))
                wr["hr_track_radar"] = SL.track_hr_error(binfo, r_peaks, w, w + WIN_S)[2]
                for k in SL.FEATURES:
                    wr["radar_" + k] = fr[k]
                    wr["ecg_" + k] = fe[k]
                win_rows.append(wr)
            w += STEP_S

    for name, rows in (("blocks.csv", block_rows), ("windows.csv", win_rows)):
        if not rows:
            continue
        keys = list(rows[0].keys())
        with open(os.path.join(out, name), "w", newline="") as f:
            wcsv = csv.writer(f)
            wcsv.writerow(keys)
            for r in rows:
                wcsv.writerow([_num(r.get(k)) for k in keys])

    whole = SL.ibi_agreement(r_peaks, beats, blocks[0][1] + SETTLE_S, blocks[-1][2]) or {}
    summary = dict(base, session=os.path.abspath(d), collection_pairs=int(len(t)),
                   collection_rate_hz=fs_meas, ecg=ecg_info,
                   pca_explained=binfo["pca_explained"], pca_weights=binfo["pca_weights"],
                   whole={k: v for k, v in whole.items() if k != "pairs"},
                   blocks=[{k: v for k, v in r.items()} for r in block_rows])
    SL.write_json(os.path.join(out, "summary.json"), summary)
    if plots:
        _plot(out, binfo, r_peaks, ref_t, ref_ibi, rad_t, rad_ibi, blocks)
    return summary


def _plot(out, binfo, r_peaks, ref_t, ref_ibi, rad_t, rad_ibi, blocks):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    ax[0].plot(ref_t, 60 / ref_ibi, color="k", lw=0.8, label="ECG beat-to-beat HR")
    ax[0].plot(binfo["t_frames"], 60 * binfo["f_track"], color="tab:red", lw=1.4, label="radar HR track")
    ax[0].set_ylabel("HR (bpm)")
    ax[0].legend(fontsize=8)
    ax[1].plot(ref_t, 1000 * ref_ibi, color="k", lw=0.8, label="ECG NN")
    ax[1].plot(rad_t, 1000 * rad_ibi, ".", ms=3, color="tab:red", label="radar NN")
    ax[1].set_ylabel("IBI (ms)")
    ax[1].set_xlabel("s")
    ax[1].legend(fontsize=8)
    for name, b0, b1 in blocks:
        for a in ax:
            a.axvspan(b0, b1, color="#eeeeee" if blocks.index((name, b0, b1)) % 2 else "#f8f8f8", zorder=0)
        ax[0].text(b0, ax[0].get_ylim()[1], name, fontsize=7, va="top")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "session.png"), dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", nargs="+")
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args()
    rc = 0
    for d in expand_paths(a.sessions):
        if not os.path.isdir(d) or not os.path.exists(os.path.join(d, "events.csv")):
            continue
        try:
            s = analyse(d, plots=not a.no_plots)
        except Exception as e:      # noqa: BLE001 - keep going over many sessions
            print(f"{d}: FAILED {e}")
            rc = 1
            continue
        w = s["whole"]
        print(f"{s['participant']} {s['condition']}: {s['collection_rate_hz']:.1f} pairs/s | "
              f"IBI cov {w.get('coverage_pct', float('nan')):.0f}% MAE {w.get('mae_ms', float('nan')):.0f} ms "
              f"r {w.get('pearson_r', float('nan')):+.2f}")
        for b in s["blocks"]:
            print(f"   {b['block']:16s} HR track {b['hr_track_mae_bpm']:5.1f} bpm | radar HR {b['hr_radar_track']:5.1f} "
                  f"/ ECG {b['hr_ecg']:5.1f} | BR {b['breath_rate_radar']:4.1f}/min")
    return rc


if __name__ == "__main__":
    sys.exit(main())
