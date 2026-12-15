"""Shared analysis code for the radar-h10-study (frozen method, 2026-10-14).

Radar beats come from the method validated in signal-correlation (CH02/CH03,
not re-tuned): collection-mode tiles (channels A/C, rows 8-15, zero-Doppler
column) -> unwrapped phase per (row, channel) -> respiration cancellation,
cardiac band-pass -> first principal component of all 16 -> Viterbi HR
track with spectral whitening -> phase demodulation -> one beat per cycle.

The reference is the Polar H10 ECG (Pan-Tompkins R peaks). The ECG is never
used to shape radar beats; it only scores them.
"""
import csv
import json
import os

import numpy as np
from scipy.signal import welch

from hrv import dsp
from hrv.compare import compare
from hrv.session import RADAR_RAW, Beats, fit_clock, load_h10_ecg, read_csv
from sigcorr import collection_hrv as CH
from sigcorr import radar_hrv as RH

ROWS, BINS, FIRST_ROW = 8, 32, 8
COLLECTION_FS = 14.1          # A/C pairs per second with the 460800-baud radar app
NN_FRAC = 0.30                # NN filter: |IBI - local median| > 20 % -> excluded
LAG_RANGE = (-0.2, 1.0)       # radar beat marker vs R peak (s), for beat matching
MATCH_TOL = 0.15              # s


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_events(session_dir, t_start):
    """events.csv written by run_session.py: (t, kind, value) on the session clock."""
    path = os.path.join(session_dir, "events.csv")
    out = []
    if os.path.exists(path):
        with open(path) as f:
            for row in csv.DictReader(f):
                out.append((float(row["host_t"]) - t_start, row["kind"], row["value"]))
    return out


def blocks_from_events(events):
    """[(name, t0, t1)] from block_start/block_end events."""
    starts, out = {}, []
    for t, kind, value in events:
        if kind == "block_start":
            starts[value] = t
        elif kind == "block_end" and value in starts:
            out.append((value, starts.pop(value), t))
    return sorted(out, key=lambda b: b[1])


def load_tiles(session_dir, t_start):
    """Collection frames -> (t, A, C): A/C pairs of one acquisition, matched by
    consecutive frame id (at 460800 baud C follows A by ~25 ms)."""
    d = read_csv(os.path.join(session_dir, RADAR_RAW))
    sel = (d["type"] == "0A32") | (d["type"] == "0A34")
    if not sel.any():
        raise ValueError("no collection frames in %s" % session_dir)
    clock = fit_clock(d["dev_us"][sel] * 1e-6, d["host_t"][sel])
    frames = []
    for dv, ty, hx, fi in zip(d["dev_us"][sel], d["type"][sel], d["hex"][sel], d["id"][sel]):
        try:
            b = bytes.fromhex(str(hx).strip())
        except ValueError:      # baris terpotong di jalur serial
            continue
        if len(b) != ROWS * BINS * 4:
            continue
        v = np.frombuffer(b, dtype="<i2").astype(float).reshape(ROWS, BINS, 2)
        frames.append((float(clock(dv * 1e-6)) - t_start, ty, v[..., 0] + 1j * v[..., 1], int(fi)))
    t, A, C = [], [], []
    i = 0
    while i < len(frames) - 1:
        (t1, ty1, v1, i1), (t2, ty2, v2, i2) = frames[i], frames[i + 1]
        if ty1 == "0A32" and ty2 == "0A34" and (i2 - i1) % 65536 == 1 and abs(t2 - t1) < 0.2:
            t.append(t1)
            A.append(v1)
            C.append(v2)
            i += 2
        else:
            i += 1
    return np.array(t), np.array(A), np.array(C)


def ecg_r_peaks(session_dir, t_start):
    ecg, info = load_h10_ecg(session_dir, t_start)
    return ecg.t[0] + dsp.pan_tompkins(ecg.x, ecg.fs), info


# ---------------------------------------------------------------------------
# Radar beats (frozen method)
# ---------------------------------------------------------------------------

def radar_beats(t, A, C, fs=COLLECTION_FS):
    """Returns (beat times, info dict with track, fused signal, PCA weights)."""
    cfg = RH.RadarHRVConfig(hr_band=(1.0, min(3.0, 0.45 * fs)))
    tg, ph = CH.phases(t, A, C, fs)
    y, weights, ev = CH.fuse_pca(ph, fs, cfg)
    beats, info = CH.collection_beats(tg, y, fs, cfg, refine=False)
    info.update(tg=tg, y=y, pca_explained=ev,
                pca_weights={"%d%s" % (FIRST_ROW + k[0], k[1]): float(v) for k, v in weights.items()},
                phases=ph)
    return beats.t, info


def breathing_rate(tg, phases, fs, t0, t1, band=(0.1, 0.7), top=4):
    """Breaths/min in [t0, t1], radar only: each (row, channel) phase is
    detrended and band-passed to 0.1-0.7 Hz (6-42 /min), its Welch peak
    taken; the median over the `top` signals with the most breathing power."""
    m = (tg >= t0) & (tg < t1)
    if m.sum() < 20 * fs:
        return np.nan
    peaks = []
    for x in phases.values():
        seg = x[m] - np.polyval(np.polyfit(np.arange(m.sum()), x[m], 1), np.arange(m.sum()))
        y = dsp.bandpass(seg, fs, band, order=2)
        f, p = welch(y, fs=fs, nperseg=min(len(y), int(40 * fs)), nfft=4096)
        b = (f >= band[0]) & (f <= band[1])
        peaks.append((p[b].max(), 60 * f[b][np.argmax(p[b])]))
    peaks.sort(reverse=True)
    return float(np.median([bpm for _, bpm in peaks[:top]]))


# ---------------------------------------------------------------------------
# Intervals and features
# ---------------------------------------------------------------------------

def nn_intervals(beat_t, frac=NN_FRAC):
    t = np.asarray(beat_t, float)
    if len(t) < 3:
        return np.array([]), np.array([])
    ibi = np.diff(t)
    bad = RH.artifact_flags(t, frac)[1:]
    ok = (ibi > 0.3) & (ibi < 2.0) & ~bad
    return t[1:][ok], ibi[ok]


FEATURES = ("meanNN", "meanHR", "SDNN", "RMSSD", "pNN50", "SD1", "SD2",
            "LF", "HF", "LF_HF", "peak_Hz")


def hrv_features(t_end, ibi, t0, t1, min_beats=20):
    """Time- and frequency-domain HRV of NN intervals ending in [t0, t1)."""
    m = (t_end >= t0) & (t_end < t1)
    te, x = t_end[m], ibi[m] * 1000.0
    if len(x) < min_beats:
        return None
    d = np.diff(x)
    sd1 = np.sqrt(0.5) * np.std(d)
    sdnn = np.std(x)
    out = {"n": int(len(x)), "meanNN": x.mean(), "meanHR": 60000.0 / x.mean(), "SDNN": sdnn,
           "RMSSD": np.sqrt(np.mean(d ** 2)), "pNN50": 100 * np.mean(np.abs(d) > 50),
           "SD1": sd1, "SD2": np.sqrt(max(2 * sdnn ** 2 - sd1 ** 2, 0.0))}
    g = np.arange(te[0], te[-1], 0.25)                       # 4 Hz tachogram
    if len(g) < 40:
        return None
    y = np.interp(g, te, x)
    f, p = welch(y - y.mean(), fs=4.0, nperseg=min(len(y), 240))
    df = f[1] - f[0]
    lf = p[(f >= 0.04) & (f < 0.15)].sum() * df
    hf = p[(f >= 0.15) & (f < 0.40)].sum() * df
    band = (f >= 0.04) & (f < 0.40)
    out.update(LF=lf, HF=hf, LF_HF=lf / hf if hf > 0 else np.nan, peak_Hz=f[band][np.argmax(p[band])])
    return out


def ibi_agreement(ref_t, test_t, t0, t1):
    """Beat matching + paired-IBI agreement in [t0, t1] (hrv.compare)."""
    rm = (ref_t > t0) & (ref_t < t1)
    tm = (test_t > t0) & (test_t < t1)
    if rm.sum() < 10 or tm.sum() < 10:
        return None
    ref = Beats(t=ref_t[rm], bad=RH.artifact_flags(ref_t[rm], NN_FRAC))
    test = Beats(t=test_t[tm], bad=RH.artifact_flags(test_t[tm], NN_FRAC))
    r = compare(ref, test, MATCH_TOL, lag_range_s=LAG_RANGE)
    if "error" in r or r["agreement"].get("n_pairs", 0) < 3:
        return None
    a = r["agreement"]
    return {"coverage_pct": r["coverage_pct"], "n_pairs": a["n_pairs"], "mae_ms": a["mae_ms"],
            "bias_ms": a["bias_ms"], "loa_ms": 1.96 * a["sd_ms"], "pearson_r": a["pearson_r"],
            "pairs": r["pairs"]}


def track_hr_error(info, ref_t, t0, t1):
    from sigcorr.correlation import ecg_hr_at
    tf, f = info["t_frames"], info["f_track"]
    m = (tf >= t0) & (tf < t1)
    e = ecg_hr_at(tf[m], ref_t)
    ok = np.isfinite(e)
    if ok.sum() < 5:
        return np.nan, np.nan, np.nan, np.nan
    err = 60 * f[m][ok] - e[ok]
    return (float(np.mean(np.abs(err))), float(100 * np.mean(np.abs(err) <= 5)),
            float(np.mean(60 * f[m][ok])), float(np.mean(e[ok])))


def write_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))
