"""Signal extraction and beat detection.

Heartbeat-signal extraction (Yu et al. 2026, Sec. 3.3):
    wpt_band()      wavelet packet transform, keep the level-L nodes whose band
                    covers the cardiac component, reconstruct
    bandpass()      Butterworth band-pass baseline (the paper's "BPF" method)

Beat detection:
    detect_ao()     the paper's Algorithm 1 (Hilbert envelope -> per-beat
                    window -> IM/IC troughs -> AO = max between them)
    detect_peaks()  adaptive peak picking for narrow-band (pulse-like) signals
    postprocess()   decision rules of Choudhary et al. (2021), Algorithm 1:
                    insert missed beats, drop false positives
    pan_tompkins()  R-peak detection on the Polar H10 ECG (reference)
"""
import numpy as np
import pywt
from scipy.signal import (butter, find_peaks, hilbert, resample_poly,
                          sosfiltfilt, welch)

# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------


def wpt_band(x, fs, band, wavelet="db8", level=6):
    """Reconstruct ``x`` from the level-``level`` wavelet-packet nodes whose
    centre frequency lies inside ``band`` (Hz).

    Node ``i`` (1-based, frequency order) covers
    ``[(i-1), i] * fs / 2 / 2**level`` — Eq. 22 of the paper. The paper uses
    db45 on 200 Hz data; at the MR60BHA2's ~15.7 Hz a 90-tap db45 filter is far
    longer than one level-6 sub-band, so a shorter Daubechies wavelet is the
    default here.

    Returns ``(y, info)`` with the selected node numbers and the energy
    percentage of every node (the paper's Fig. 3).
    """
    x = np.asarray(x, dtype=float)
    wp = pywt.WaveletPacket(x, wavelet, mode="symmetric", maxlevel=level)
    nodes = wp.get_level(level, order="freq")
    width = fs / 2.0 / 2 ** level
    out = pywt.WaveletPacket(None, wavelet, mode="symmetric", maxlevel=level)
    selected = []
    for i, node in enumerate(nodes):
        centre = (i + 0.5) * width
        if band[0] <= centre <= band[1]:
            out[node.path] = node.data
            selected.append(i + 1)
    if not selected:
        raise ValueError("WPT band %s Hz selects no node (node width %.3f Hz)" % (band, width))
    y = out.reconstruct(update=False)[: len(x)]
    energy = np.array([np.sum(n.data ** 2) for n in nodes])
    info = {
        "node_width_hz": width,
        "selected_nodes": selected,
        "energy_pct": 100.0 * energy / energy.sum(),
    }
    return y, info


def bandpass(x, fs, band, order=4):
    """Zero-phase Butterworth band-pass (keeps beat timing unshifted)."""
    hi = min(band[1], 0.45 * fs)
    sos = butter(order, [band[0], hi], btype="band", fs=fs, output="sos")
    return sosfiltfilt(sos, x)


def upsample(x, fs, target_fs=200.0):
    """Polyphase upsampling by an integer factor towards ``target_fs``.

    The paper's detector parameters are in seconds at 200 Hz; interpolating
    the ~15.7 Hz radar stream lets fiducial points land between radar frames
    instead of being quantised to 50 ms."""
    up = max(1, int(round(target_fs / fs)))
    return resample_poly(x, up, 1), fs * up


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def dominant_period(x, fs, band=(0.7, 3.0)):
    """Heartbeat period (s) from the strongest Welch peak inside ``band``."""
    nper = int(min(len(x), 16 * fs))
    f, p = welch(x - np.mean(x), fs=fs, nperseg=nper)
    m = (f >= band[0]) & (f <= band[1])
    if not np.any(m):
        return 1.0
    return 1.0 / f[m][np.argmax(p[m])]


def moving_rms(x, n):
    n = max(1, int(n))
    k = np.ones(n) / n
    return np.sqrt(np.convolve(x ** 2, k, mode="same")) + 1e-12


def refine_peak(x, i):
    """Sub-sample peak position by parabolic interpolation."""
    if i <= 0 or i >= len(x) - 1:
        return float(i)
    a, b, c = x[i - 1], x[i], x[i + 1]
    den = a - 2 * b + c
    return float(i) if den == 0 else i + 0.5 * (a - c) / den


# ---------------------------------------------------------------------------
# Beat detectors
# ---------------------------------------------------------------------------


def detect_ao(x, fs, min_dist_frac=0.6, delta1_s=0.15, delta2_s=0.1):
    """AO-point detection, Algorithm 1 of Yu et al. (2026).

    1. Upper/lower envelopes via the Hilbert transform.
    2. Envelope peaks (upper) and troughs (lower), at least
       ``min_dist_frac`` x IBI apart (the paper's 0.6*fs = 0.6 s at 60 bpm,
       made relative so faster heart rates are not clipped).
    3. Keep cycles whose peak/trough positions differ by < ``delta1_s``.
    4. Around each trough (+-``delta2_s``) the two lowest local minima are
       the IM and IC points; AO is the maximum between them.

    Step 4 uses *local minima*: the paper's pseudo-code takes the lowest and
    second-lowest samples, which on a smooth (interpolated) signal are
    neighbouring samples of the same trough. If fewer than two minima exist
    in the window, AO falls back to the window maximum.
    Returns beat times in seconds from the start of ``x``.
    """
    x = np.asarray(x, dtype=float) - np.mean(x)
    env = np.abs(hilbert(x))
    upper, lower = env, -env
    T = dominant_period(env, fs)
    dist = max(1, int(min_dist_frac * T * fs))
    x1, _ = find_peaks(upper, distance=dist)
    x2, _ = find_peaks(-lower, distance=dist)
    if len(x1) == 0 or len(x2) == 0:
        return np.array([])
    d1, d2 = int(delta1_s * fs), int(delta2_s * fs)
    out = []
    for p in x1:
        q = x2[np.argmin(np.abs(x2 - p))]
        if abs(p - q) >= d1:
            continue
        a, b = max(0, q - d2), min(len(x), q + d2 + 1)
        seg = x[a:b]
        mins, _ = find_peaks(-seg)
        if len(mins) >= 2:
            im, ic = sorted(mins[np.argsort(seg[mins])[:2]])
            i_ao = a + im + int(np.argmax(seg[im:ic + 1]))
        else:
            i_ao = a + int(np.argmax(seg))
        out.append(refine_peak(x, i_ao))
    return np.unique(np.round(np.array(out), 3)) / fs


def detect_peaks(x, fs, min_dist_frac=0.5, prominence=0.3):
    """Adaptive peak picking for pulse-like (narrow-band) heartbeat signals.

    The signal is normalised by its moving RMS (radar amplitude drifts with
    posture/distance), peaks must be ``min_dist_frac`` x the dominant period
    apart and stand out by ``prominence`` normalised units.
    """
    x = np.asarray(x, dtype=float) - np.mean(x)
    T = dominant_period(x, fs)
    xn = x / moving_rms(x, 3 * T * fs)
    peaks, _ = find_peaks(xn, distance=max(1, int(min_dist_frac * T * fs)),
                          prominence=prominence)
    return np.array([refine_peak(xn, i) for i in peaks]) / fs


def postprocess(beats_t, x, fs, th_frac=0.1, tau_frac=0.25):
    """Decision-rule correction of detected beats (Choudhary et al. 2021,
    Algorithm 1), applied to beat times in seconds.

    With D the successive intervals and M their median:
      * missed beat: D_i - M > 3*TH -> insert argmax of x between the two
        beats (excluding tau at each end); repeated until no gap is left;
      * false positive on systole: D_j < 0.3*M -> drop beat j+1;
      * false positive on diastole: D_r - M < -TH and D_r+1 - M < -TH ->
        drop beat r+1 (an extra beat splitting one interval in two).
    The paper does not give TH; ``th_frac`` * M is used.
    """
    p = list(np.sort(beats_t))
    if len(p) < 4:
        return np.asarray(p)

    def stats(p):
        d = np.diff(p)
        return d, np.median(d)

    d, m = stats(p)
    th, tau = th_frac * m, tau_frac * m
    i = 0
    while i < len(p) - 1:                      # missed beats
        if p[i + 1] - p[i] - m > 3 * th:
            a = int((p[i] + tau) * fs)
            b = int((p[i + 1] - tau) * fs)
            if b > a + 1:
                p.insert(i + 1, (a + int(np.argmax(x[a:b]))) / fs)
                continue
        i += 1
    d, m = stats(p)
    j = 0
    while j < len(p) - 1:                      # false positives, systole
        if p[j + 1] - p[j] < 0.3 * m:
            del p[j + 1]
        else:
            j += 1
    d, m = stats(p)
    th = th_frac * m
    r = 0
    while r < len(p) - 2:                      # false positives, diastole
        if (p[r + 1] - p[r] - m) < -th and (p[r + 2] - p[r + 1] - m) < -th:
            del p[r + 1]
        else:
            r += 1
    return np.asarray(p)


def pan_tompkins(ecg, fs):
    """Pan-Tompkins style R-peak detection (the paper's ECG reference).

    5-15 Hz band-pass -> derivative -> squaring -> 150 ms moving-window
    integration -> peaks above 40 % of the local (rolling median) peak height
    -> R location refined to the band-passed ECG maximum and interpolated.
    Polarity is chosen from the dominant QRS deflection.
    Returns R-peak times in seconds from the start of ``ecg``.
    """
    ecg = np.asarray(ecg, dtype=float)
    bp = bandpass(ecg, fs, (5.0, 15.0), order=2)
    der = np.gradient(bp)
    mwi = np.convolve(der ** 2, np.ones(int(0.15 * fs)) / int(0.15 * fs), mode="same")
    cand, props = find_peaks(mwi, distance=int(0.25 * fs), height=0)
    if len(cand) == 0:
        return np.array([])
    h = props["peak_heights"]
    # Local QRS level: 90th percentile of nearby candidates (T waves and noise
    # make up a large share of candidates, so a median would sit too low).
    win = 10
    ref = np.array([np.percentile(h[max(0, i - win): i + win + 1], 90) for i in range(len(h))])
    keep = h > 0.3 * ref
    cand, h = cand[keep], h[keep]
    # T-wave discrimination: a candidate within 360 ms of the previous QRS
    # must be at least half as strong to count as a new beat.
    acc = []
    for c, hc in zip(cand, h):
        if acc and c - acc[-1][0] < 0.36 * fs and hc < 0.5 * acc[-1][1]:
            continue
        acc.append((c, hc))
    cand = np.array([c for c, _ in acc], dtype=int)

    sign = 1.0 if np.max(bp) >= -np.min(bp) else -1.0
    sig = sign * bandpass(ecg, fs, (1.0, 40.0), order=2)
    out = []
    w0, w1 = int(0.12 * fs), int(0.05 * fs)
    for c in cand:
        a, b = max(0, c - w0), min(len(sig), c + w1 + 1)
        i = a + int(np.argmax(sig[a:b]))
        out.append(refine_peak(sig, i))
    return np.unique(np.round(np.array(out), 3)) / fs
