"""Radar-only heartbeat extraction aimed at H10-like HRV.

Uses nothing but the MR60BHA2 phase stream; the ECG is only used later to
*score* the result. Steps:

1. cancel_respiration()  The chest's breathing motion is ~10-100x larger
   than the cardiac motion and is not sinusoidal, so its harmonics land in
   the cardiac band (in the recorded sessions the dominant "cardiac band"
   peak was a breathing harmonic, not the heart). The breathing phase is
   taken from the radar's own low band, harmonics 1..K of it are fitted per
   short window and subtracted.
2. track_hr()            Heart-rate track through the spectrogram with a
   Viterbi search (smooth HR changes are cheap, jumps are expensive), plus a
   per-frame signal-quality index (SQI): the share of cardiac-band power
   within +-0.12 Hz of the track (fundamental + 2nd harmonic).
3. demod_beats()         The signal is heterodyned by the tracked frequency
   and low-passed (``mod_bw`` Hz, enough for respiratory sinus arrhythmia),
   which leaves the cardiac *phase deviation*. Total cardiac phase =
   integral of the track + deviation; a beat is placed at every 2*pi
   crossing. One beat per cycle by construction, and the beat-to-beat
   variability is the phase modulation the radar actually measured.
4. Beats in frames with SQI below ``sqi_min`` are flagged ``bad`` so their
   intervals are excluded from HRV (coverage drops, accuracy rises).

Limits: variability faster than ``mod_bw`` is not recoverable this way, and
nothing here can add cardiac information the module's output does not
contain (check correlation.py first).
"""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import butter, hilbert, sosfiltfilt

from hrv import dsp
from hrv.session import Beats


@dataclass
class RadarHRVConfig:
    despike: bool = False             # unwrap 2*pi + remove single-sample spikes; off: on R01 it
                                      # kept PLV but broke HR tracking (4 -> 16 bpm MAE)
    spike_jump: float = 1.0           # rad vs both neighbours
    resp_band: tuple = (0.1, 0.6)
    resp_harmonics: int = 8
    resp_win_s: float = 12.0
    hr_band: tuple = (0.8, 3.0)       # 48-180 bpm
    track_win_s: float = 24.0         # tuned on R01 (10 s: HR line lost in noise)
    track_hop_s: float = 0.5
    track_sigma_bpm: float = 1.0      # allowed HR change per hop (1 sd); tuned on R01
    harmonic_weight: float = 1.0      # 2nd-harmonic contribution; 0.5 locked onto 2x HR in R06
    harmonic3_weight: float = 0.0     # 3rd-harmonic contribution
    whiten_hz: float = 1.0            # divide each spectrum by its running median over this
                                      # width before tracking (0 = off). Stops the breathing
                                      # tail dragging the track to the band floor (CH01:
                                      # 42.9 -> 2.2 bpm; set after seeing CH01, R01-R06 mixed)
    mod_bw: float = 0.45              # Hz, phase-modulation bandwidth kept
    use_2nd_harmonic: bool = False    # True drifted on synthetic data (phase/2 ambiguity)
    sqi_min: float = 0.25
    artifact_frac: float = 0.20       # radar-only NN filter: |IBI - local median| > 20 % -> bad
    motion_factor: float = 3.5        # motion (cough, shifting) = rolling RMS > factor x median
    motion_pad_s: float = 2.0


# ---------------------------------------------------------------------------
# 0. despiking
# ---------------------------------------------------------------------------

def despike(x, jump=1.0):
    """Clean the module's ``total`` phase.

    The MR60BHA2 reports it wrapped to [-pi, pi], and 2-6 % of frames are
    single-sample spikes: > ``jump`` rad away from *both* neighbours in the
    same direction and back again (no chest moves that far in 60 ms). Their
    timing is not locked to the ECG cycle (Rayleigh p > 0.5 on R01, R02,
    F01), so they are noise; each one spreads energy over the cardiac band.
    Genuine 2*pi wraps are undone first, then each spike is replaced by the
    mean of its neighbours. A wide Hampel filter was tried and rejected: at
    16 Hz its window spans most of a heartbeat and flattened real cardiac
    peaks (R01 ensemble z 5.0 -> 1.8).
    Returns ``(clean, n_replaced)``."""
    x = np.asarray(x, float)
    d = np.diff(x)
    wraps = np.abs(np.abs(d) - 2 * np.pi) < 0.6
    d[wraps] -= np.sign(d[wraps]) * 2 * np.pi
    y = np.concatenate(([x[0]], x[0] + np.cumsum(d)))
    n_total = 0
    for _ in range(2):                       # a second pass catches adjacent pairs
        a, m, c = y[:-2], y[1:-1], y[2:]
        spike = (np.abs(m - a) > jump) & (np.abs(m - c) > jump) & (np.sign(m - a) == np.sign(m - c))
        idx = np.where(spike)[0] + 1
        y[idx] = 0.5 * (y[idx - 1] + y[idx + 1])
        n_total += len(idx)
    return y, n_total


# ---------------------------------------------------------------------------
# 1. respiration cancellation
# ---------------------------------------------------------------------------

def cancel_respiration(x, fs, cfg=RadarHRVConfig()):
    """Subtract breathing and its harmonics (phase-locked to the radar's own
    breathing phase) with windowed least squares, overlap-added."""
    x = np.asarray(x, float)
    x = x - np.polyval(np.polyfit(np.arange(len(x)), x, 1), np.arange(len(x)))
    hp = dsp.bandpass(x, fs, (0.05, 0.45 * fs), order=2)
    resp = dsp.bandpass(hp, fs, cfg.resp_band, order=2)
    theta = np.unwrap(np.angle(hilbert(resp)))
    K = cfg.resp_harmonics
    H = np.column_stack([np.ones(len(x))]
                        + [f(k * theta) for k in range(1, K + 1) for f in (np.cos, np.sin)])
    n = int(cfg.resp_win_s * fs)
    hop = max(1, n // 4)
    w = np.hanning(n)
    out = np.zeros(len(x))
    wsum = np.zeros(len(x))
    starts = list(range(0, max(1, len(x) - n + 1), hop))
    if starts[-1] + n < len(x):
        starts.append(len(x) - n)
    for s in starts:
        sl = slice(s, s + n)
        coef, *_ = np.linalg.lstsq(H[sl], hp[sl], rcond=None)
        resid = hp[sl] - H[sl] @ coef
        ww = w[: len(resid)]
        out[sl] += ww * resid
        wsum[sl] += ww
    return out / np.maximum(wsum, 1e-9), resp


# ---------------------------------------------------------------------------
# 2. HR tracking
# ---------------------------------------------------------------------------

def track_hr(y, fs, cfg=RadarHRVConfig()):
    """Viterbi HR track. Returns frame times (s from start of ``y``), track
    (Hz), SQI per frame, and the spectrogram (for plots)."""
    n = int(cfg.track_win_s * fs)
    hop = max(1, int(cfg.track_hop_s * fs))
    nfft = max(2048, 1 << int(np.ceil(np.log2(n * 8))))
    f = np.fft.rfftfreq(nfft, 1.0 / fs)
    band = (f >= cfg.hr_band[0]) & (f <= cfg.hr_band[1])
    fb = f[band]
    win = np.hanning(n)
    kw = max(3, int(cfg.whiten_hz / (f[1] - f[0])) | 1) if cfg.whiten_hz else 0
    frames, tf = [], []
    for s in range(0, len(y) - n + 1, hop):
        seg = y[s:s + n]
        p = np.abs(np.fft.rfft((seg - seg.mean()) * win, nfft)) ** 2
        if kw:
            p = p / (median_filter(p, size=kw, mode="nearest") + 1e-20)
        # harmonic sum: power at f plus weighted power at 2f (if below Nyquist)
        p2 = np.interp(2 * fb, f, p, right=0.0)
        p3 = np.interp(3 * fb, f, p, right=0.0)
        frames.append(p[band] + cfg.harmonic_weight * p2 + cfg.harmonic3_weight * p3)
        tf.append((s + n / 2) / fs)
    P = np.array(frames)
    if not len(P):
        return np.array([]), np.array([]), np.array([]), (fb, P)
    P = P / (P.sum(1, keepdims=True) + 1e-20)
    logp = np.log(P + 1e-12)
    # Viterbi with Gaussian transition in bpm
    bpm = 60 * fb
    sig = cfg.track_sigma_bpm
    trans = -0.5 * ((bpm[:, None] - bpm[None, :]) / sig) ** 2      # [prev, next]
    score = logp[0].copy()
    back = np.zeros(P.shape, dtype=int)
    for i in range(1, len(P)):
        cand = score[:, None] + trans
        back[i] = np.argmax(cand, 0)
        score = cand[back[i], np.arange(len(fb))] + logp[i]
    path = np.zeros(len(P), dtype=int)
    path[-1] = int(np.argmax(score))
    for i in range(len(P) - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    f_track = fb[path]
    near = np.abs(fb[None, :] - f_track[:, None]) < 0.12
    sqi = (P * near).sum(1)
    return np.array(tf), f_track, sqi, (fb, P)


# ---------------------------------------------------------------------------
# 3. phase-demodulation beat timing
# ---------------------------------------------------------------------------

def _demod_phase(y, fs, f_inst, k, bw):
    """Phase deviation of harmonic ``k`` around ``k * f_inst`` (radians of
    that harmonic) and its amplitude."""
    carrier = 2 * np.pi * k * np.cumsum(f_inst) / fs
    z = hilbert(y) * np.exp(-1j * carrier)
    sos = butter(2, bw, btype="low", fs=fs, output="sos")
    zb = sosfiltfilt(sos, z.real) + 1j * sosfiltfilt(sos, z.imag)
    return np.unwrap(np.angle(zb)), np.abs(zb)


def demod_beats(y, fs, t_frames, f_track, cfg=RadarHRVConfig()):
    """Beat times (s from start of ``y``) from the demodulated cardiac phase."""
    t = np.arange(len(y)) / fs
    f_inst = np.interp(t, t_frames, f_track)
    band = (max(0.5, cfg.hr_band[0] - 0.3), min(2 * cfg.hr_band[1] + 0.5, 0.45 * fs))
    yc = dsp.bandpass(y, fs, band, order=2)
    psi1, a1 = _demod_phase(yc, fs, f_inst, 1, cfg.mod_bw)
    psi = psi1
    if cfg.use_2nd_harmonic and 2 * f_inst.max() + cfg.mod_bw < 0.5 * fs:
        psi2, a2 = _demod_phase(yc, fs, f_inst, 2, 2 * cfg.mod_bw)
        psi2 = psi2 / 2.0
        psi2 += np.median(psi1 - psi2)       # constant offset is arbitrary
        wt1, wt2 = np.median(a1) ** 2, np.median(a2) ** 2
        psi = (wt1 * psi1 + wt2 * psi2) / (wt1 + wt2)
    phase = 2 * np.pi * np.cumsum(f_inst) / fs + psi
    cyc = phase / (2 * np.pi)
    k = np.arange(np.ceil(cyc[0]), np.floor(cyc[-1]) + 1)
    # cycle count must be monotonic for interpolation; enforce it
    cyc_m = np.maximum.accumulate(cyc)
    keep = np.concatenate(([True], np.diff(cyc_m) > 0))
    beats = np.interp(k, cyc_m[keep], t[keep])
    return beats


# ---------------------------------------------------------------------------
# Full method
# ---------------------------------------------------------------------------

def detect_motion(x, fs, factor=3.5, pad_s=2.0):
    """Intervals (s from start of ``x``) of gross body motion such as
    coughing or shifting: the rolling RMS (1 s) of the >0.6 Hz radar phase
    exceeds ``factor`` x its median. Cardiac motion is far below that, so
    normal beats never trigger it. Padded by ``pad_s`` on both sides."""
    x = np.asarray(x, float)
    hp = dsp.bandpass(x - x.mean(), fs, (0.6, 0.45 * fs), order=2)
    n = max(1, int(fs))
    rms = np.sqrt(np.convolve(hp ** 2, np.ones(n) / n, mode="same"))
    hot = rms > factor * np.median(rms)
    out = []
    i = 0
    while i < len(hot):
        if hot[i]:
            j = i
            while j < len(hot) and hot[j]:
                j += 1
            a, b = i / fs - pad_s, j / fs + pad_s
            if out and a <= out[-1][1]:
                out[-1] = (out[-1][0], b)
            else:
                out.append((a, b))
            i = j
        else:
            i += 1
    return out


def artifact_flags(bt, frac):
    """Flag beats whose preceding interval differs by more than ``frac``
    from the median of its +-5 neighbours (radar-only, no ECG involved)."""
    bad = np.zeros(len(bt), dtype=bool)
    if len(bt) < 3 or not frac:
        return bad
    ibi = np.diff(bt)
    med = np.array([np.median(ibi[max(0, i - 5): i + 6]) for i in range(len(ibi))])
    bad[1:] = np.abs(ibi - med) > frac * med
    return bad


def radar_beats(sig, cfg=RadarHRVConfig(), cancel_resp=True):
    """Run the full method on one radar :class:`hrv.session.Signal`.

    ``cancel_resp=False`` for streams without a breathing component (the
    module's own band-passed ``heart`` channel): there the "breathing phase"
    would be noise and the harmonic fit would eat the cardiac signal.

    Returns ``(beats, info)``: :class:`Beats` on the session clock, with
    ``bad`` set for beats in low-SQI frames (and in radar gaps), and an info
    dict with the intermediate signals for diagnostics/plots."""
    fs = sig.fs
    x, n_spikes = despike(sig.x, cfg.spike_jump) if cfg.despike else (sig.x, 0)
    motion = detect_motion(x, fs, cfg.motion_factor, cfg.motion_pad_s)
    if cancel_resp:
        clean, resp = cancel_respiration(x, fs, cfg)
    else:
        clean = dsp.bandpass(x - np.mean(x), fs, (0.05, 0.45 * fs), order=2)
        resp = np.zeros_like(clean)
    tf, f_track, sqi, spec = track_hr(clean, fs, cfg)
    if not len(tf):
        return Beats(t=np.array([])), {}
    bt = demod_beats(clean, fs, tf, f_track, cfg)
    sqi_at = np.interp(bt, tf, sqi)
    artifact = artifact_flags(bt, cfg.artifact_frac)
    bad = (sqi_at < cfg.sqi_min) | artifact
    t0 = sig.t[0]
    motion = [(t0 + a, t0 + b) for a, b in motion]
    beats = Beats(t=t0 + bt, gaps=list(sig.gaps) + motion, bad=bad)
    info = {
        "t": sig.t, "clean": clean, "resp": resp,
        "t_frames": t0 + tf, "f_track": f_track, "sqi": sqi,
        "spec_f": spec[0], "spec_P": spec[1],
        "pct_beats_good": float(100 * np.mean(~bad)) if len(bad) else 0.0,
        "artifact_t": t0 + bt[artifact],
        "despiked": x,
        "n_spikes": n_spikes,
        "motion": motion,
        "motion_s": float(sum(b - a for a, b in motion)),
    }
    return beats, info


def with_sqi(beats, info, sqi_min):
    """Same beats re-gated at another SQI threshold."""
    sqi_at = np.interp(beats.t, info["t_frames"], info["sqi"])
    return Beats(t=beats.t, gaps=beats.gaps,
                 bad=(sqi_at < sqi_min) | np.isin(beats.t, info["artifact_t"]))
