"""HRV metrics and agreement between a test beat series and the ECG reference.

Metric definitions follow Yu et al. (2026), Eq. 23-25, with two standard
corrections: pNN50 counts *absolute* successive differences, and it is a
percentage of the successive-difference count (N-1), not of N.
"""
import numpy as np
from scipy.signal import find_peaks, medfilt

from .session import Beats

IBI_MIN_S, IBI_MAX_S = 0.25, 2.0       # 30-240 bpm: physiologic bounds


# ---------------------------------------------------------------------------
# Intervals
# ---------------------------------------------------------------------------


def ibi_series(beats, nn_filter="none"):
    """Intervals between consecutive beats.

    Returns ``(t_end, ibi_s, valid)``. An interval is invalid when it is out
    of physiologic bounds, its end beat is flagged ``bad``, or it spans a
    data gap. ``nn_filter="median20"`` additionally rejects intervals that
    differ by more than 20 % from the median of their +-5 neighbours.
    """
    t = beats.t
    if len(t) < 2:
        return np.array([]), np.array([]), np.array([], dtype=bool)
    ibi = np.diff(t)
    valid = (ibi > IBI_MIN_S) & (ibi < IBI_MAX_S) & ~beats.bad[1:]
    for g0, g1 in beats.gaps:
        valid &= ~((t[:-1] < g1) & (t[1:] > g0))
    if nn_filter == "median20":
        med = np.array([np.median(ibi[max(0, i - 5): i + 6]) for i in range(len(ibi))])
        valid &= np.abs(ibi - med) <= 0.2 * med
    elif nn_filter != "none":
        raise ValueError("unknown nn_filter %r" % nn_filter)
    return t[1:], ibi, valid


def hrv_metrics(ibi_s, valid):
    """Time-domain HRV of an interval series (ms / bpm / %)."""
    ibi_ms = np.asarray(ibi_s) * 1000.0
    valid = np.asarray(valid, dtype=bool)
    nn = ibi_ms[valid]
    succ = valid[1:] & valid[:-1]
    sd = np.diff(ibi_ms)[succ]
    if len(nn) < 3 or len(sd) < 2:
        return {"n_nn": int(len(nn)), "meanNN": np.nan, "meanHR": np.nan,
                "SDNN": np.nan, "RMSSD": np.nan, "pNN50": np.nan}
    return {
        "n_nn": int(len(nn)),
        "meanNN": float(np.mean(nn)),
        "meanHR": float(np.mean(60000.0 / nn)),
        "SDNN": float(np.sqrt(np.mean((nn - nn.mean()) ** 2))),   # Eq. 23 (1/N)
        "RMSSD": float(np.sqrt(np.mean(sd ** 2))),                 # Eq. 24
        "pNN50": float(100.0 * np.mean(np.abs(sd) > 50.0)),        # Eq. 25, |diff|
    }


def hrv_in_span(beats, t0, t1, nn_filter="none"):
    t_end, ibi, valid = ibi_series(beats, nn_filter)
    starts = t_end - ibi
    m = (starts >= t0) & (t_end <= t1)
    return hrv_metrics(ibi[m], valid[m])


# ---------------------------------------------------------------------------
# Alignment and matching
# ---------------------------------------------------------------------------


def _inst_hr(beats, grid):
    """Instantaneous heart rate on ``grid``; a 5-beat median filter keeps
    spurious/missed beats from dominating the cross-correlation."""
    t_end, ibi, valid = ibi_series(beats)
    if valid.sum() < 8:
        return None
    return np.interp(grid, t_end[valid], 60.0 / medfilt(ibi[valid], 5))


def _nearest(ref_t, t):
    j = np.clip(np.searchsorted(ref_t, t), 1, len(ref_t) - 1)
    left, right = ref_t[j - 1], ref_t[j]
    pick = np.where(np.abs(t - left) <= np.abs(right - t), j - 1, j)
    return pick, t - ref_t[pick]


def estimate_lag(ref, test, lag_range_s=(-1.0, 3.0)):
    """Constant delay of ``test`` relative to ``ref`` in seconds.

    Mechanical (radar) and optical (PPG) beats trail the ECG R peak by the
    pre-ejection period / pulse transit time, and each stream has its own
    transport latency. A coarse lag comes from cross-correlating the two
    instantaneous heart-rate curves within ``lag_range_s``; it is refined
    with the median offset between each test beat and its nearest R peak.
    A narrow range matters: lags one beat apart correlate almost equally
    well, and picking the wrong one pairs every interval with its neighbour.
    """
    t0 = max(ref.t[0], test.t[0])
    t1 = min(ref.t[-1], test.t[-1])
    step = 0.05
    lo, hi = int(np.floor(lag_range_s[0] / step)), int(np.ceil(lag_range_s[1] / step))
    lag = 0.5 * (lag_range_s[0] + lag_range_s[1])
    if t1 - t0 > 30.0:
        grid = np.arange(t0, t1, step)
        a, b = _inst_hr(ref, grid), _inst_hr(test, grid)
        if a is not None and b is not None:
            a, b = a - a.mean(), b - b.mean()
            # b(t) ~ a(t - lag): compare a[i] with b[i + k]
            xc = [np.dot(a[max(0, -k): len(a) - max(0, k)], b[max(0, k): len(b) - max(0, -k)])
                  / (len(a) - abs(k)) for k in range(lo, hi + 1)]
            lag = (lo + int(np.argmax(xc))) * step
    half = 0.3 * np.median(np.diff(ref.t))
    for _ in range(3):
        _, d = _nearest(ref.t, test.t - lag)
        d = d[np.abs(d) < half]
        if len(d) == 0:
            break
        lag += float(np.median(d))
    return lag


def _shift(beats, lag):
    return Beats(t=beats.t - lag, gaps=[(a - lag, b - lag) for a, b in beats.gaps], bad=beats.bad)


def resolve_beat_ambiguity(ref, test, lag, lag_range_s, tol_s, max_beats=3):
    """Pick the right whole-beat offset.

    Lags one heartbeat apart line up beats equally well, and on short or
    low-variability recordings the heart-rate cross-correlation cannot tell
    them apart (seen on a real H10: RR paired with the previous R-R interval).
    Whole-beat candidates (see below) are re-refined and the one whose paired
    intervals differ least (median |error|) wins; coverage must stay within
    80 % of the best candidate's so a sparse lucky match cannot win.
    """
    ibi = float(np.median(np.diff(ref.t)))
    lo, hi = lag_range_s
    # Candidates: peaks of the histogram of every test-minus-ref beat offset
    # inside the allowed range. The true lag and its whole-beat aliases all
    # show up as peaks, so none can be stepped over.
    offs = []
    for t in test.t:
        r = ref.t[(ref.t >= t - hi) & (ref.t <= t - lo)]
        offs.extend(t - r)
    starts = [lag]
    if offs:
        bw = 0.01
        h, edges = np.histogram(offs, bins=np.arange(lo, hi + bw, bw))
        h = np.convolve(h, np.ones(3), mode="same")
        peaks, _ = find_peaks(np.concatenate(([0], h, [0])), distance=max(1, int(0.5 * ibi / bw)))
        peaks = peaks - 1
        peaks = peaks[np.argsort(h[peaks])[::-1][: 2 * max_beats + 1]]
        starts += list(edges[peaks] + bw / 2)
    cands = []
    for c in starts:
        _, d = _nearest(ref.t, test.t - c)
        d = d[np.abs(d) < tol_s]
        if len(d):
            c += float(np.median(d))
        _, r_ibi, s_ibi, _ = paired_ibis(ref, _shift(test, c), tol_s)
        if len(r_ibi) >= 3:
            cands.append((c, len(r_ibi), float(np.median(np.abs(s_ibi - r_ibi)))))
    if not cands:
        return lag
    best_n = max(n for _, n, _ in cands)
    ok = [c for c in cands if c[1] >= 0.8 * best_n]
    return min(ok, key=lambda c: c[2])[0]


def match_beats(ref_t, test_t, tol_s):
    """One-to-one nearest matching; returns ``test_of_ref`` (index into
    ``test_t`` per reference beat, -1 if unmatched)."""
    test_of_ref = -np.ones(len(ref_t), dtype=int)
    if len(ref_t) < 2 or len(test_t) == 0:
        return test_of_ref
    j, d = _nearest(ref_t, test_t)
    for i in np.argsort(np.abs(d)):
        if abs(d[i]) <= tol_s and test_of_ref[j[i]] < 0:
            test_of_ref[j[i]] = i
    return test_of_ref


def paired_ibis(ref, test, tol_s, nn_filter="none"):
    """Reference/test interval pairs over the same two heartbeats.

    A pair exists when both R peaks of a reference interval are matched to
    *consecutive* test beats and both intervals are valid. Returns
    ``(t, ref_ibi_s, test_ibi_s, test_of_ref)``.
    """
    test_of_ref = match_beats(ref.t, test.t, tol_s)
    _, r_ibi, r_ok = ibi_series(ref, nn_filter)
    _, s_ibi, s_ok = ibi_series(test, nn_filter)
    a, b = test_of_ref[:-1], test_of_ref[1:]
    ok = (a >= 0) & (b == a + 1) & r_ok
    idx = np.where(ok)[0]
    idx = idx[s_ok[a[idx]]]
    return ref.t[idx + 1], r_ibi[idx], s_ibi[a[idx]], test_of_ref


def agreement(ref_ibi_s, test_ibi_s):
    """IBI agreement: Bland-Altman bias/LoA, MAE, MRE, RMSE, Pearson r."""
    r = np.asarray(ref_ibi_s) * 1000.0
    s = np.asarray(test_ibi_s) * 1000.0
    n = len(r)
    if n < 3:
        return {"n_pairs": n}
    e = s - r
    bias, sd = float(np.mean(e)), float(np.std(e, ddof=1))
    return {
        "n_pairs": n,
        "bias_ms": bias,
        "sd_ms": sd,
        "loa_low_ms": bias - 1.96 * sd,
        "loa_high_ms": bias + 1.96 * sd,
        "mae_ms": float(np.mean(np.abs(e))),
        "mre_pct": float(100.0 * np.mean(np.abs(e) / r)),
        "rmse_ms": float(np.sqrt(np.mean(e ** 2))),
        "pearson_r": float(np.corrcoef(r, s)[0, 1]),
    }


def compare(ref, test, tol_s=0.15, nn_filter="none", window_s=None, step_s=None,
            lag_range_s=(-1.0, 3.0)):
    """Full comparison of one test beat series against the reference.

    Returns a dict with the lag, beat-level sensitivity/PPV, IBI agreement,
    HRV over the common span (test vs reference, absolute errors) and,
    if ``window_s`` is set, the same HRV comparison per sliding window.
    """
    if len(test.t) < 3 or len(ref.t) < 3:
        return {"error": "not enough beats"}
    lag = resolve_beat_ambiguity(ref, test, estimate_lag(ref, test, lag_range_s),
                                 lag_range_s, tol_s)
    shifted = _shift(test, lag)
    t0 = max(ref.t[0], shifted.t[0])
    t1 = min(ref.t[-1], shifted.t[-1])
    in_ref = (ref.t >= t0) & (ref.t <= t1)
    in_test = (shifted.t >= t0) & (shifted.t <= t1)

    t_pair, r_ibi, s_ibi, test_of_ref = paired_ibis(ref, shifted, tol_s, nn_filter)
    keep = (t_pair - r_ibi >= t0) & (t_pair <= t1)
    t_pair, r_ibi, s_ibi = t_pair[keep], r_ibi[keep], s_ibi[keep]
    matched = (test_of_ref >= 0) & in_ref
    test_matched = np.zeros(len(shifted.t), dtype=bool)
    test_matched[test_of_ref[test_of_ref >= 0]] = True
    res = {
        "lag_s": lag,
        "span_s": (t0, t1),
        "beats_ref": int(in_ref.sum()),
        "beats_test": int(in_test.sum()),
        "sensitivity_pct": float(100.0 * matched.sum() / max(1, in_ref.sum())),
        "ppv_pct": float(100.0 * (test_matched & in_test).sum() / max(1, in_test.sum())),
        "agreement": agreement(r_ibi, s_ibi),
        "pairs": (t_pair, r_ibi, s_ibi),
        "shifted": shifted,
    }
    res["coverage_pct"] = float(100.0 * len(r_ibi) / max(1, in_ref.sum() - 1))
    res["hrv_test"] = hrv_in_span(shifted, t0, t1, nn_filter)
    res["hrv_ref"] = hrv_in_span(ref, t0, t1, nn_filter)
    res["hrv_abs_err"] = {k: abs(res["hrv_test"][k] - res["hrv_ref"][k])
                          for k in ("meanNN", "meanHR", "SDNN", "RMSSD", "pNN50")}
    if window_s:
        step_s = step_s or window_s
        rows = []
        w = t0
        while w + window_s <= t1 + 1e-9:
            ht = hrv_in_span(shifted, w, w + window_s, nn_filter)
            hr = hrv_in_span(ref, w, w + window_s, nn_filter)
            rows.append({"t0": w, "t1": w + window_s, "test": ht, "ref": hr})
            w += step_s
        res["windows"] = rows
    return res
