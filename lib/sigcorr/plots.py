"""Figures for one session (matplotlib, written as PNG)."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from hrv.compare import ibi_series  # noqa: E402

from . import correlation as C  # noqa: E402

ECG_C, NEW_C, OLD_C, MOD_C = "#222222", "#c0392b", "#2e86c1", "#8e44ad"


def _save(fig, out_dir, name):
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, name), dpi=130)
    plt.close(fig)


def ensemble(out_dir, curves):
    n = len(curves)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 3.2), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, (name, e) in zip(axes, curves.items()):
        if "mean" not in e:
            ax.set_title(name + "\n(too few beats)")
            continue
        lag = e["lags"] * 1000
        mu = e["mean"] - e["mean"].mean()
        ax.fill_between(lag, mu - 2 * e["sem"], mu + 2 * e["sem"], color=NEW_C, alpha=0.2, lw=0)
        ax.plot(lag, mu, color=NEW_C, lw=1.6)
        half = e["null_p95"] / 2
        ax.axhspan(-half, half, color="#999999", alpha=0.18, lw=0, label="95% surrogate p2p")
        ax.axvline(0, color=ECG_C, lw=0.8, ls="--")
        ax.set_title(f"{name}\nz={e['z']:.1f}  p={e['p_value']:.3f}", fontsize=9)
        ax.set_xlabel("ms from ECG R peak")
    axes[0].set_ylabel("radar (a.u.)")
    axes[0].legend(fontsize=7, loc="upper right")
    fig.suptitle("Radar signal averaged on ECG R peaks (grey = what chance gives)", fontsize=10)
    _save(fig, out_dir, "ensemble.png")


def hr_tracking(out_dir, ref, skip, new_info, module):
    fig, (ax, axq) = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1]})
    t_end, ibi, ok = ibi_series(ref)
    ax.plot(t_end[ok], 60 / ibi[ok], color=ECG_C, lw=0.8, label="ECG (beat-to-beat)")
    colors = {"total": NEW_C, "heart": OLD_C}
    for ch, inf in new_info.items():
        ax.plot(inf["t_frames"], 60 * inf["f_track"], color=colors[ch], lw=1.2,
                label=f"radar track ({ch})")
        axq.plot(inf["t_frames"], inf["sqi"], color=colors[ch], lw=1, label=ch)
    if module.get("hr"):
        ax.plot(module["hr_t"], module["hr"], ".", color=MOD_C, ms=3, label="MR60BHA2 module HR")
    for a in (ax, axq):
        a.axvspan(min(ax.get_xlim()[0], 0), skip, color="#dddddd", alpha=0.5, lw=0)
    ax.set_ylabel("HR (bpm)")
    ax.legend(fontsize=8, ncol=4, loc="upper left")
    axq.set_ylabel("SQI")
    axq.set_xlabel("time (s)  (grey = warm-up, not scored)")
    _save(fig, out_dir, "hr_tracking.png")


def spectrogram(out_dir, ref, new_info):
    n = len(new_info)
    fig, axes = plt.subplots(n, 1, figsize=(11, 3.2 * n), sharex=True)
    axes = np.atleast_1d(axes)
    t_end, ibi, ok = ibi_series(ref)
    for ax, (ch, inf) in zip(axes, new_info.items()):
        P = inf["spec_P"]
        if not len(P):
            continue
        ax.pcolormesh(inf["t_frames"], 60 * inf["spec_f"], np.log(P.T + 1e-12),
                      shading="auto", cmap="magma")
        ax.plot(t_end[ok], 60 / ibi[ok], color="#00e5ff", lw=0.7, label="ECG HR")
        ax.plot(inf["t_frames"], 60 * inf["f_track"], color="white", lw=1, ls="--", label="radar track")
        ax.set_ylabel(f"{ch}\nbpm")
        ax.legend(fontsize=8, loc="upper right")
    axes[-1].set_xlabel("time (s)")
    fig.suptitle("Radar spectrogram after respiration cancellation (cardiac band)", fontsize=10)
    _save(fig, out_dir, "spectrogram.png")


def tachogram_and_ba(out_dir, ref, results):
    fig, ax = plt.subplots(figsize=(11, 3.6))
    t_end, ibi, ok = ibi_series(ref)
    ax.plot(t_end[ok], 1000 * ibi[ok], color=ECG_C, lw=1, label="ECG")
    for name, c in (("new_heart", OLD_C), ("new_total", NEW_C)):
        r = results.get(name, {})
        if "pairs" in r and len(r["pairs"][0]):
            t, ri, si = r["pairs"]
            ax.plot(t, 1000 * si, ".", ms=3, color=c, label=f"radar {name} (paired IBIs)")
    ax.set_ylabel("IBI (ms)")
    ax.set_xlabel("time (s)")
    ax.legend(fontsize=8)
    _save(fig, out_dir, "tachogram.png")

    names = [n for n in results if "pairs" in results[n] and len(results[n]["pairs"][0]) >= 3]
    if not names:
        return
    fig, axes = plt.subplots(1, len(names), figsize=(3.4 * len(names), 3.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, n in zip(axes, names):
        _, ri, si = results[n]["pairs"]
        mean, diff = 500 * (ri + si), 1000 * (si - ri)
        a = results[n]["agreement"]
        ax.plot(mean, diff, ".", ms=3, alpha=0.6)
        for v, ls in ((a["bias_ms"], "-"), (a["loa_low_ms"], "--"), (a["loa_high_ms"], "--")):
            ax.axhline(v, color="k", lw=0.8, ls=ls)
        ax.set_title(f"{n}\nbias {a['bias_ms']:.0f}  LoA ±{1.96 * a['sd_ms']:.0f} ms", fontsize=9)
        ax.set_xlabel("mean IBI (ms)")
    axes[0].set_ylabel("source − ECG (ms)")
    _save(fig, out_dir, "bland_altman.png")


def hrv_bars(out_dir, results):
    keys = ("SDNN", "RMSSD", "pNN50", "meanHR")
    names = [n for n, r in results.items() if "error" not in r]
    fig, axes = plt.subplots(1, len(keys), figsize=(13, 3.4))
    for ax, k in zip(axes, keys):
        ref = np.nanmean([results[n]["hrv_ref"][k] for n in names])
        vals = [results[n]["hrv_test"][k] for n in names]
        ax.bar(range(len(names)), vals, color=[NEW_C if n.startswith("new") else
                                               "#7f8c8d" if n == "h10_rr" else OLD_C for n in names])
        ax.axhline(ref, color=ECG_C, lw=1.5, label="ECG")
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=40, ha="right", fontsize=8)
        ax.set_title(k)
    axes[0].legend(fontsize=8)
    _save(fig, out_dir, "hrv_bars.png")


def all_figures(out_dir, ref, signals, skip, ens_curves, new_info, results, module):
    ensemble(out_dir, ens_curves)
    hr_tracking(out_dir, ref, skip, new_info, module)
    spectrogram(out_dir, ref, new_info)
    tachogram_and_ba(out_dir, ref, results)
    hrv_bars(out_dir, results)
