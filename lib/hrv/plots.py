"""Figures mirroring the paper: WPT energy per node (Fig. 3), heartbeat
signals vs ECG (Fig. 4/5), Bland-Altman of IBIs and per-subject RMSE box plots
(Fig. 12), plus a tachogram overlay."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .compare import ibi_series  # noqa: E402

# Fixed categorical order (one colour per source, never re-assigned).
COLORS = {
    "wpt": "#2a78d6",
    "wpt_hi": "#eb6834",
    "bpf": "#1baf7a",
    "sensor": "#eda100",
    "verity_ppi": "#e87ba4",
    "h10_rr": "#008300",
}
LABELS = {
    "wpt": "Radar WPT (cardiac band)",
    "wpt_hi": "Radar WPT harmonic + AO",
    "bpf": "Radar BPF 0.7-3 Hz",
    "sensor": "Radar module heart phase",
    "verity_ppi": "Verity Sense PPI",
    "h10_rr": "H10 RR (device)",
}
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
})


def _save(fig, out_dir, name):
    path = os.path.join(out_dir, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def wpt_energy(out_dir, wpt_info, fs):
    """Energy share of each level-L wavelet-packet node (log scale), with the
    nodes kept by the two WPT methods highlighted."""
    e = wpt_info["wpt"]["energy_pct"]
    width = wpt_info["wpt"]["node_width_hz"]
    centres = (np.arange(len(e)) + 0.5) * width
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.bar(centres, e, width=width * 0.85, color="#c3c2b7", edgecolor="none")
    for name in ("wpt", "wpt_hi"):
        sel = np.array(wpt_info[name]["selected_nodes"]) - 1
        ax.bar(centres[sel], e[sel], width=width * 0.85, color=COLORS[name],
               edgecolor="none", label=LABELS[name])
    ax.set_yscale("log")
    ax.set_xlabel("Node centre frequency (Hz)  —  node width %.3f Hz, fs %.2f Hz" % (width, fs))
    ax.set_ylabel("Energy (%)")
    ax.set_title("Wavelet-packet energy per node (cf. paper Fig. 3)")
    ax.legend(frameon=False, loc="upper right")
    return _save(fig, out_dir, "wpt_energy.png")


def signals(out_dir, ecg, ref, waves, sources, results, span_s=20.0):
    """A ``span_s`` excerpt: ECG with R peaks, then each radar waveform with
    its detected beats (lag-corrected markers line up with the R peaks)."""
    names = [n for n in ("wpt", "wpt_hi", "bpf", "sensor") if n in waves]
    t_mid = 0.5 * (ref.t[0] + ref.t[-1])
    a, b = t_mid - span_s / 2, t_mid + span_s / 2
    fig, axes = plt.subplots(len(names) + 1, 1, figsize=(9, 1.5 * (len(names) + 1)), sharex=True)
    axes = np.atleast_1d(axes)
    m = (ecg.t >= a) & (ecg.t <= b)
    axes[0].plot(ecg.t[m], ecg.x[m] / 1000.0, color=INK2, lw=1.0)
    r = ref.t[(ref.t >= a) & (ref.t <= b)]
    axes[0].plot(r, np.interp(r, ecg.t, ecg.x) / 1000.0, "v", color=INK, ms=4)
    axes[0].set_ylabel("ECG (mV)")
    axes[0].set_title("Polar H10 ECG and radar heartbeat signals (beats lag-corrected)")
    for ax, n in zip(axes[1:], names):
        t, y, _ = waves[n]
        y = y.copy()
        for g0, g1 in sources[n].gaps:      # don't draw interpolation over dropouts
            y[(t > g0) & (t < g1)] = np.nan
        lag = results.get(n, {}).get("lag_s", 0.0)
        mm = (t - lag >= a) & (t - lag <= b)
        ax.plot(t[mm] - lag, y[mm], color=COLORS[n], lw=1.2)
        bt = sources[n].t
        bt = bt[(bt - lag >= a) & (bt - lag <= b)]
        ax.plot(bt - lag, np.interp(bt, t, y), "o", color=COLORS[n], ms=4,
                markeredgecolor=SURFACE, markeredgewidth=1.0)
        for x in r:
            ax.axvline(x, color=GRID, lw=0.8, zorder=0)
        ax.set_ylabel(n, rotation=0, ha="right", va="center")
        ax.set_yticks([])
    axes[-1].set_xlabel("Session time (s)")
    return _save(fig, out_dir, "signals.png")


def bland_altman(out_dir, pairs_by_source, name="bland_altman.png", title=None):
    """IBI Bland-Altman small multiples, one panel per source."""
    names = [n for n in COLORS if n in pairs_by_source and len(pairs_by_source[n][0]) > 2]
    if not names:
        return None
    cols = min(3, len(names))
    rows = int(np.ceil(len(names) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.0 * rows), squeeze=False)
    for ax in axes.flat[len(names):]:
        ax.set_visible(False)
    for ax, n in zip(axes.flat, names):
        r, s = (np.asarray(v) for v in pairs_by_source[n])
        mean, diff = (r + s) / 2, s - r
        bias, sd = diff.mean(), diff.std(ddof=1)
        ax.scatter(mean, diff, s=9, color=COLORS[n], alpha=0.55, edgecolors="none")
        ax.axhline(bias, color=INK, lw=1.0)
        for v in (bias - 1.96 * sd, bias + 1.96 * sd):
            ax.axhline(v, color=INK2, lw=1.0, ls="--")
        ax.set_title(LABELS[n], fontsize=9)
        lo = min(diff.min(), bias - 1.96 * sd)
        hi = max(diff.max(), bias + 1.96 * sd)
        ax.set_ylim(lo - 0.08 * (hi - lo), hi + 0.45 * (hi - lo))   # headroom for the stats
        ax.text(0.02, 0.97, "bias %.1f ms\nLoA %.1f / %.1f ms\nRMSE %.1f ms   n=%d"
                % (bias, bias - 1.96 * sd, bias + 1.96 * sd, np.sqrt(np.mean(diff ** 2)), len(r)),
                transform=ax.transAxes, va="top", fontsize=7.5, color=INK2)
        ax.set_xlabel("Mean IBI (ms)")
        ax.set_ylabel("Test − ECG (ms)")
    fig.suptitle(title or "IBI agreement with Polar H10 ECG (cf. paper Fig. 12)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return _save(fig, out_dir, name)


def tachogram(out_dir, ref, results):
    names = [n for n in COLORS if n in results and "shifted" in results[n]]
    if not names:
        return None
    fig, axes = plt.subplots(len(names), 1, figsize=(9, 1.6 * len(names)), sharex=True, squeeze=False)
    def valid_ibi(beats):
        t, ibi, ok = ibi_series(beats)
        return t, np.where(ok, ibi * 1000, np.nan)    # gaps/out-of-range break the line

    rt, ri = valid_ibi(ref)
    for ax, n in zip(axes[:, 0], names):
        ax.plot(rt, ri, color=INK2, lw=1.0, label="ECG RR")
        ax.plot(*valid_ibi(results[n]["shifted"]), color=COLORS[n], lw=1.0, label=LABELS[n])
        lo, hi = np.nanpercentile(ri, [1, 99])
        ax.set_ylim(lo - 150, hi + 150)
        ax.set_ylabel("IBI (ms)")
        ax.legend(frameon=False, loc="upper right", fontsize=7.5, ncol=2)
    axes[0, 0].set_title("Tachogram: each source vs ECG RR")
    axes[-1, 0].set_xlabel("Session time (s)")
    return _save(fig, out_dir, "tachogram.png")


def rmse_boxplot(out_dir, rmse_by_source):
    """Per-subject IBI RMSE distribution per source (cf. Fig. 12 box plot)."""
    names = [n for n in COLORS if rmse_by_source.get(n)]
    if not names:
        return None
    fig, ax = plt.subplots(figsize=(1.3 * len(names) + 2, 3.4))
    bp = ax.boxplot([rmse_by_source[n] for n in names], patch_artist=True, widths=0.5)
    for patch, n in zip(bp["boxes"], names):
        patch.set_facecolor(COLORS[n])
        patch.set_alpha(0.75)
        patch.set_edgecolor(INK2)
    for k in ("whiskers", "caps", "medians"):
        for line in bp[k]:
            line.set_color(INK2)
    ax.set_xticks(range(1, len(names) + 1), [LABELS[n] for n in names], rotation=20, ha="right")
    ax.set_ylabel("IBI RMSE per subject (ms)")
    ax.set_title("IBI RMSE vs ECG across subjects")
    return _save(fig, out_dir, "rmse_boxplot.png")


def session_figures(out_dir, ecg, ref, waves, sources, results, wpt_info, cfg):
    if wpt_info:
        radar_fs = 2 * wpt_info["wpt"]["node_width_hz"] * 2 ** cfg.level
        wpt_energy(out_dir, wpt_info, radar_fs)
    if waves:
        signals(out_dir, ecg, ref, waves, sources, results)
    pairs = {n: (r["pairs"][1] * 1000, r["pairs"][2] * 1000)
             for n, r in results.items() if "pairs" in r}
    bland_altman(out_dir, pairs)
    tachogram(out_dir, ref, results)
