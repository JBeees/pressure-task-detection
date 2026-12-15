"""Does the radar signal carry the heartbeat that the ECG sees?

All tests use the ECG R peaks only as a *reference clock*; none of them
change the radar signal.

ensemble_average()  cut the radar signal at every R peak and average. A real
                    cardiac component adds up coherently; noise and breathing
                    do not. Significance comes from surrogates in which each
                    cut point is moved by a random fraction of a beat (rhythm
                    kept, phase locking destroyed).
phase_locking()     phase-locking value between the radar's Hilbert phase and
                    the ECG cardiac phase (0 = unrelated, 1 = locked), overall
                    and per window, with the same surrogate test.
spectral_hr()       per window: the radar's dominant frequency in the cardiac
                    band vs the ECG heart rate.
"""
import numpy as np
from scipy.signal import hilbert, welch


def _segments(t, y, times, lags):
    ok = (times + lags[0] >= t[0]) & (times + lags[-1] <= t[-1])
    times = times[ok]
    if not len(times):
        return np.empty((0, len(lags)))
    return np.interp(times[:, None] + lags[None, :], t, y)


def _jitter(r_peaks, rng):
    """Move each R peak forward by a random fraction of its own interval."""
    ibi = np.diff(r_peaks)
    return r_peaks[:-1] + rng.uniform(0, 1, len(ibi)) * ibi


def ensemble_average(t, y, r_peaks, pre=0.2, post=0.8, n_surr=200, seed=0):
    """R-locked average of ``y`` (on time axis ``t``) with a surrogate test.

    Returns lags, mean, standard error, peak-to-peak of the mean, the
    surrogate p2p distribution summary, z-score and one-sided p-value, and
    the mean correlation of single beats with the leave-one-out template
    (beat-to-beat consistency)."""
    rng = np.random.default_rng(seed)
    fs = 1.0 / np.median(np.diff(t))
    lags = np.arange(-pre, post, 1.0 / fs)
    seg = _segments(t, y, r_peaks, lags)
    if len(seg) < 10:
        return {"n_beats": int(len(seg))}
    mean = seg.mean(0)
    p2p = float(np.ptp(mean))
    null = np.array([np.ptp(_segments(t, y, _jitter(r_peaks, rng), lags).mean(0))
                     for _ in range(n_surr)])
    total = seg.sum(0)
    loo = [np.corrcoef(s, (total - s) / (len(seg) - 1))[0, 1] for s in seg]
    return {
        "n_beats": int(len(seg)),
        "lags": lags,
        "mean": mean,
        "sem": seg.std(0, ddof=1) / np.sqrt(len(seg)),
        "p2p": p2p,
        "null_mean": float(null.mean()),
        "null_sd": float(null.std()),
        "null_p95": float(np.percentile(null, 95)),
        "z": float((p2p - null.mean()) / (null.std() + 1e-12)),
        "p_value": float((1 + np.sum(null >= p2p)) / (1 + n_surr)),
        "beat_consistency": float(np.nanmean(loo)),
        "peak_lag_s": float(lags[np.argmax(np.abs(mean - mean.mean()))]),
    }


def cardiac_phase(t, r_peaks):
    """ECG cardiac phase (radians): +2*pi per R-R interval, linear inside."""
    return 2 * np.pi * np.interp(t, r_peaks, np.arange(len(r_peaks)))


def _plv(dphi):
    return float(np.abs(np.mean(np.exp(1j * dphi)))) if len(dphi) else np.nan


def phase_locking(t, y, r_peaks, window_s=30.0, n_surr=100, seed=0, keep=None):
    """PLV between the radar's phase and the ECG cardiac phase.

    ``y`` should already be band-limited to the cardiac band. Returns the
    overall PLV, its surrogate 95th percentile and p-value, and per-window
    PLV (``t_win``, ``plv_win``).

    Note: radar samples are correlated over ~1 beat, so the PLV of unrelated
    signals is ~1/sqrt(number of beats), not 1/sqrt(samples); hence the
    surrogate threshold rather than a fixed one.
    """
    rng = np.random.default_rng(seed)
    inr = (t > r_peaks[0]) & (t < r_peaks[-1])
    keep = np.ones(len(t), bool) if keep is None else np.asarray(keep, bool)
    ph_r = np.angle(hilbert(y - y.mean()))     # on the full signal, then select
    sel = inr & keep
    t, ph_r = t[sel], ph_r[sel]
    if len(t) < 10:
        return {}
    ph_e = cardiac_phase(t, r_peaks)
    plv = _plv(ph_r - ph_e)
    null = []
    for _ in range(n_surr):
        jr = np.sort(_jitter(r_peaks, rng))
        m = (t > jr[0]) & (t < jr[-1])
        null.append(_plv(ph_r[m] - cardiac_phase(t[m], jr)))
    null = np.array(null)
    edges = np.arange(t[0], t[-1] - window_s + 1e-9, window_s / 2)
    t_win, plv_win = [], []
    for a in edges:
        m = (t >= a) & (t < a + window_s)
        t_win.append(a + window_s / 2)
        plv_win.append(_plv(ph_r[m] - ph_e[m]))
    # Mean phase difference -> delay of the radar's cardiac event behind R.
    mean_dphi = float(np.angle(np.mean(np.exp(1j * (ph_r - ph_e)))))
    return {
        "plv": plv,
        "null_p95": float(np.percentile(null, 95)),
        "p_value": float((1 + np.sum(null >= plv)) / (1 + n_surr)),
        "t_win": np.array(t_win),
        "plv_win": np.array(plv_win),
        "pct_windows_locked": float(100 * np.mean(np.array(plv_win) > np.percentile(null, 95)))
        if plv_win else np.nan,
        "mean_phase_rad": mean_dphi,
    }


def ecg_hr_at(t, r_peaks):
    """ECG heart rate (bpm) at times ``t``: median of the beats in +-4 s."""
    ibi = np.diff(r_peaks)
    mid = r_peaks[1:]
    out = np.full(len(t), np.nan)
    for i, tt in enumerate(t):
        m = np.abs(mid - tt) < 4.0
        if m.sum() >= 2:
            out[i] = 60.0 / np.median(ibi[m])
    return out


def spectral_hr(t, y, fs, r_peaks, window_s=16.0, step_s=2.0, band=(0.7, 3.0)):
    """Dominant radar frequency in ``band`` per window vs ECG heart rate.

    Returns per-window times, radar bpm, ECG bpm, and summary error stats
    (MAE, % of windows within 5 bpm)."""
    n = int(window_s * fs)
    nfft = max(4096, 1 << int(np.ceil(np.log2(n * 8))))
    win = np.hanning(n)
    f = np.fft.rfftfreq(nfft, 1.0 / fs)
    b = (f >= band[0]) & (f <= band[1])
    tw, rad = [], []
    for s in range(0, len(y) - n, int(step_s * fs)):
        seg = y[s:s + n] - np.mean(y[s:s + n])
        p = np.abs(np.fft.rfft(seg * win, nfft)) ** 2
        tw.append(t[s + n // 2])
        rad.append(60.0 * f[b][np.argmax(p[b])])
    tw, rad = np.array(tw), np.array(rad)
    ecg = ecg_hr_at(tw, r_peaks)
    ok = np.isfinite(ecg)
    err = rad[ok] - ecg[ok]
    return {
        "t": tw, "radar_bpm": rad, "ecg_bpm": ecg,
        "mae_bpm": float(np.mean(np.abs(err))) if ok.any() else np.nan,
        "pct_within_5bpm": float(100 * np.mean(np.abs(err) <= 5)) if ok.any() else np.nan,
    }


def coherence_at_hr(y, fs, r_peaks, t):
    """Welch PSD of ``y``: power ratio at the ECG HR (+-0.08 Hz) vs the
    median of the cardiac band. >~3 means a visible cardiac line."""
    f_hr = 1.0 / np.median(np.diff(r_peaks))
    f, p = welch(y - y.mean(), fs=fs, nperseg=int(min(len(y), 32 * fs)))
    band = (f > 0.7) & (f < 3.0)
    near = band & (np.abs(f - f_hr) < 0.08)
    return float(p[near].max() / np.median(p[band])) if near.any() else np.nan
