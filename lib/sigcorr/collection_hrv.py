"""Beats from collection-mode tiles (complex range-Doppler, channels A and C).

Radar-only; the ECG is used later for scoring only.

1. phases()        unwrapped zero-Doppler phase of every (row, channel) on a
                   uniform grid (8 rows x 2 channels = 16 signals).
2. fuse_pca()      each signal: breathing harmonics cancelled, band-passed to
                   the cardiac band, standardised; the first principal
                   component of the 16 is a data-driven beam: rows/channels
                   that carry the same heartbeat add up, uncorrelated noise
                   averages out.
3. refine_template()  provisional beats (tracker + phase demodulation) ->
                   median beat template -> each beat moved to the best
                   cross-correlation lag within +-max_shift_s, parabolic
                   sub-sample; repeated a few times.
"""
import numpy as np

from hrv import dsp
from hrv.session import Beats, Signal

from . import radar_hrv as RH


def phases(t, A, C, fs):
    """{(row_index, 'A'|'C'): phase} on grid ``tg``."""
    tg = np.arange(t[0], t[-1], 1.0 / fs)
    out = {}
    for name, Z in (("A", A), ("C", C)):
        for k in range(Z.shape[1]):
            z = Z[:, k, 0] - np.mean(Z[:, k, 0])
            out[(k, name)] = np.interp(tg, t, np.unwrap(np.angle(z)))
    return tg, out


def cardiac_band(x, fs, cfg, band=(0.8, 3.5)):
    clean, _ = RH.cancel_respiration(x, fs, cfg)
    return dsp.bandpass(clean, fs, (band[0], min(band[1], 0.45 * fs)), order=2)


def fuse_pca(sigs, fs, cfg=RH.RadarHRVConfig(), keys=None):
    """First principal component of the cardiac-band signals, scaled to unit
    variance. Returns (y, weights dict, explained variance share)."""
    keys = keys or sorted(sigs)
    X = np.array([cardiac_band(sigs[k], fs, cfg) for k in keys])
    X = (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-12)
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    y = Vt[0] * S[0] / np.sqrt(X.shape[1])
    w = dict(zip(keys, U[:, 0]))
    return y / (y.std() + 1e-12), w, float(S[0] ** 2 / np.sum(S ** 2))


def refine_template(y, fs, beats_s, pre=0.25, post=0.45, max_shift_s=0.12, iters=3):
    """Move each beat to its best match with the median beat template."""
    b = np.asarray(beats_s, float)
    npre, npost = int(pre * fs), int(post * fs)
    maxs = int(max_shift_s * fs)
    for _ in range(iters):
        idx = np.round(b * fs).astype(int)
        ok = (idx - npre - maxs >= 0) & (idx + npost + maxs < len(y))
        if ok.sum() < 5:
            return b
        segs = np.array([y[i - npre:i + npost] for i in idx[ok]])
        tmpl = np.median(segs, axis=0)
        tmpl = tmpl - tmpl.mean()
        new = b.copy()
        for j, i in zip(np.where(ok)[0], idx[ok]):
            cc = np.array([np.dot(y[i - npre + s:i + npost + s] - y[i - npre + s:i + npost + s].mean(), tmpl)
                           for s in range(-maxs, maxs + 1)])
            k = int(np.argmax(cc))
            frac = 0.0
            if 0 < k < len(cc) - 1:
                den = cc[k - 1] - 2 * cc[k] + cc[k + 1]
                if den != 0:
                    frac = 0.5 * (cc[k - 1] - cc[k + 1]) / den
            new[j] = (i + (k - maxs) + frac) / fs
        b = new
    return np.sort(b)


def collection_beats(tg, y, fs, cfg=RH.RadarHRVConfig(), refine=True):
    """Tracker + demodulation on the fused signal, then template refinement.
    Returns (Beats, info) like radar_hrv.radar_beats."""
    tf, f_track, sqi, spec = RH.track_hr(y, fs, cfg)
    bt = RH.demod_beats(y, fs, tf, f_track, cfg)
    if refine:
        bt = refine_template(y, fs, bt)
    art = RH.artifact_flags(bt, cfg.artifact_frac)
    beats = Beats(t=tg[0] + bt, bad=art)
    return beats, {"t_frames": tg[0] + tf, "f_track": f_track, "sqi": sqi}
