"""Session folder layout, loading and clock reconstruction.

A session folder (written by ``record.py`` or ``hrv.simulate``) contains::

    meta.json         start time, subject, devices, notes
    radar_phase.csv   host_t, dev_us, id, total, breath, heart
    radar_vitals.csv  host_t, dev_us, kind, v1, v2      (HR/BR/DI/ST lines)
    radar_raw.csv     host_t, dev_us, id, type, len, hex (other report types,
                      firmware RW lines: presence, position, state, ...)
    h10_ecg.csv       host_t, frame_ts_ns, j, n, uv      (one row per sample)
    h10_rr.csv        host_t, hr, rr_ms                  (one row per RR)
    verity_ppi.csv    host_t, frame_ts_ns, j, n, hr, ppi_ms, err_ms, flags

``host_t`` is ``time.monotonic()`` on the recording computer, the common clock
of all streams. Device clocks (ESP timer, Polar timestamps) are steadier, so
they are used for sample spacing and then mapped onto the host clock.
All times returned by the loaders are seconds since the session start.
"""
import csv
import json
import os
from dataclasses import dataclass, field

import numpy as np

from .protocol import H10_ECG_FS

RADAR_PHASE = "radar_phase.csv"
RADAR_VITALS = "radar_vitals.csv"
RADAR_RAW = "radar_raw.csv"
H10_ECG = "h10_ecg.csv"
H10_RR = "h10_rr.csv"
VERITY_PPI = "verity_ppi.csv"
META = "meta.json"

COLUMNS = {
    RADAR_PHASE: ["host_t", "dev_us", "id", "total", "breath", "heart"],
    RADAR_VITALS: ["host_t", "dev_us", "kind", "v1", "v2"],
    RADAR_RAW: ["host_t", "dev_us", "id", "type", "len", "hex"],
    H10_ECG: ["host_t", "frame_ts_ns", "j", "n", "uv"],
    H10_RR: ["host_t", "hr", "rr_ms"],
    VERITY_PPI: ["host_t", "frame_ts_ns", "j", "n", "hr", "ppi_ms", "err_ms", "flags"],
}


@dataclass
class Signal:
    """Uniformly sampled signal on the session clock."""
    t: np.ndarray            # seconds since session start
    x: np.ndarray
    fs: float
    gaps: list = field(default_factory=list)   # [(t_start, t_end)] of missing data


@dataclass
class Beats:
    """Beat times on the session clock plus where the source had no data.

    ``bad`` marks beats whose *preceding* interval must not be trusted (e.g.
    a PPI sample flagged invalid by the Verity Sense)."""
    t: np.ndarray
    gaps: list = field(default_factory=list)
    bad: np.ndarray = None

    def __post_init__(self):
        self.t = np.asarray(self.t, dtype=float)
        if self.bad is None:
            self.bad = np.zeros(len(self.t), dtype=bool)


def read_csv(path):
    """Read a session CSV into a dict of numpy arrays (strings stay strings)."""
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    if not rows:
        return {}
    header, body = rows[0], rows[1:]
    cols = {}
    for i, name in enumerate(header):
        vals = [r[i] if i < len(r) else "" for r in body]
        try:
            cols[name] = np.array([float(v) if v != "" else np.nan for v in vals])
        except ValueError:
            cols[name] = np.array(vals)
    return cols


def load_meta(session_dir):
    path = os.path.join(session_dir, META)
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


# ---------------------------------------------------------------------------
# Clock helpers
# ---------------------------------------------------------------------------

def fit_clock(dev_t, host_t, latency_pct=2.0):
    """Map a device clock onto the host clock: ``host = a * dev + b``.

    Transport latency (USB, BLE) only ever *delays* host timestamps, so after a
    least-squares slope the offset is pinned to a low percentile of the
    residuals (the lower envelope) instead of the mean. Returns a callable.
    """
    dev_t = np.asarray(dev_t, dtype=float)
    host_t = np.asarray(host_t, dtype=float)
    if len(dev_t) < 2 or np.ptp(dev_t) <= 0:
        off = np.min(host_t - dev_t) if len(dev_t) else 0.0
        return lambda d: np.asarray(d, dtype=float) + off
    a, b = np.polyfit(dev_t - dev_t[0], host_t, 1)
    resid = host_t - (a * (dev_t - dev_t[0]) + b)
    b += np.percentile(resid, latency_pct)
    d0 = dev_t[0]
    return lambda d: a * (np.asarray(d, dtype=float) - d0) + b


def _find_gaps(t, max_dt):
    dt = np.diff(t)
    idx = np.where(dt > max_dt)[0]
    return [(float(t[i]), float(t[i + 1])) for i in idx]


# ---------------------------------------------------------------------------
# Radar
# ---------------------------------------------------------------------------

def radar_timebase(dev_t, span=8):
    """Assign each radar frame to an index on a uniform sample grid.

    The module computes phase on its own fixed-rate frame clock, so the best
    time estimate for frame ``k`` is ``t0 + k / fs`` — not the arrival time.
    Measured on a real MR60BHA2 (fw 1.6.x): phase frames come at ~15.67 Hz
    but in pairs, with gaps alternating ~52 / ~75 ms (output scheduling, the
    pair period is steady). So the frame period is taken from ``span``-frame
    differences, which averages that pattern out, and each gap advances the
    index by ``round(gap / period)``: 52 and 75 ms both count as one frame,
    a dropped frame (>= ~115 ms) as two.

    Returns ``(k, t0, fs, precise)``. ``precise`` is False for the legacy HB
    firmware, whose 100 ms UART reads deliver frames in batches with equal
    timestamps; then frames are simply assumed consecutive.
    """
    dev_t = np.asarray(dev_t, dtype=float)
    n = len(dev_t)
    dt = np.diff(dev_t)
    if n > 3 * span:
        p0 = np.median(dev_t[span:] - dev_t[:-span]) / span
    else:
        p0 = (dev_t[-1] - dev_t[0]) / max(1, n - 1)
    precise = p0 > 0 and np.mean(dt < 0.25 * p0) < 0.05
    if precise:
        steps = np.maximum(1, np.round(dt / p0)).astype(int)
    else:
        steps = np.ones(n - 1, dtype=int)
    k = np.concatenate(([0], np.cumsum(steps)))
    period, t0 = np.polyfit(k, dev_t, 1)
    return k, t0, 1.0 / period, bool(precise)


def _radar_segment(host_t, dev_t, chans):
    """Uniform-grid reconstruction of one continuous run of the ESP clock."""
    order = np.argsort(dev_t, kind="stable")
    host_t, dev_t = host_t[order], dev_t[order]
    k, t0, fs, precise = radar_timebase(dev_t)
    k, first = np.unique(k, return_index=True)
    clock = fit_clock(t0 + k / fs, host_t[first])
    kk = np.arange(k[-1] + 1)
    t_known = clock(t0 + k / fs)
    return {
        "t": clock(t0 + kk / fs),
        "x": {c: np.interp(kk, k, v[order][first]) for c, v in chans.items()},
        "fs": fs, "precise": precise, "frames": len(k),
        "missing": len(kk) - len(k), "t_known": t_known,
    }


def load_radar(session_dir, t_start):
    """Load the radar phase stream as three uniformly sampled channels.

    Returns ``(signals, info)`` where ``signals`` maps ``total``/``breath``/
    ``heart`` to :class:`Signal` on the session clock.

    If the board rebooted mid-session (USB dropout; the recorder reconnects),
    the ESP clock restarts: the stream is split at every backwards jump of
    ``dev_us``, each run gets its own time base, and the runs are joined on
    one grid with the dropout marked as a gap.
    """
    d = read_csv(os.path.join(session_dir, RADAR_PHASE))
    if not len(d.get("host_t", [])):
        raise ValueError("radar_phase.csv has no frames")
    host_t = d["host_t"]
    dev_t = d["dev_us"] * 1e-6
    chans = {c: d[c] for c in ("total", "breath", "heart")}
    cuts = np.where(np.diff(dev_t) < -1.0)[0] + 1          # clock restarted
    bounds = [0] + list(cuts) + [len(dev_t)]
    segs = [_radar_segment(host_t[a:b], dev_t[a:b], {c: v[a:b] for c, v in chans.items()})
            for a, b in zip(bounds[:-1], bounds[1:]) if b - a >= 20]
    if not segs:
        raise ValueError("radar stream too short")

    fs = float(np.average([g["fs"] for g in segs], weights=[g["frames"] for g in segs]))
    t_all = np.concatenate([g["t"] for g in segs])
    t = np.arange(t_all[0], t_all[-1], 1.0 / fs)
    signals = {}
    for c in chans:
        x_all = np.concatenate([g["x"][c] for g in segs])
        signals[c] = Signal(t=t - t_start, x=np.interp(t, t_all, x_all), fs=fs)
    # Gaps longer than 0.5 s (dropped frames, reboots between runs) are
    # reported; shorter ones are just interpolated. Padded by 1 s on each side
    # because the band-pass/WPT filters ring at the edges of an interpolated
    # stretch.
    known = np.concatenate([g["t_known"] for g in segs]) - t_start
    gaps = [(a - 1.0, b + 1.0) for a, b in _find_gaps(known, 0.5)]
    for sig in signals.values():
        sig.gaps = gaps
    info = {
        "fs": fs,
        "precise_timestamps": bool(all(g["precise"] for g in segs)),
        "frames": int(sum(g["frames"] for g in segs)),
        "missing_frames": int(sum(g["missing"] for g in segs)),
        "clock_restarts": len(segs) - 1,
        "duration_s": float(t[-1] - t[0]),
    }
    return signals, info


# ---------------------------------------------------------------------------
# Polar H10 ECG
# ---------------------------------------------------------------------------

def load_h10_ecg(session_dir, t_start):
    """ECG samples on a uniform grid of the session clock.

    Within a PMD frame, sample ``j`` of ``n`` lies ``(n-1-j)/fs`` before the
    frame timestamp. Frame timestamps (device clock) are mapped onto the host
    clock, then everything is interpolated onto a uniform grid at the
    measured sample rate.
    """
    d = read_csv(os.path.join(session_dir, H10_ECG))
    ts = d["frame_ts_ns"] * 1e-9
    dev_t = ts - (d["n"] - 1 - d["j"]) / H10_ECG_FS
    last = d["j"] == d["n"] - 1
    clock = fit_clock(ts[last], d["host_t"][last])
    t = clock(dev_t) - t_start
    order = np.argsort(t, kind="stable")
    t, uv = t[order], d["uv"][order]
    keep = np.concatenate(([True], np.diff(t) > 0))
    t, uv = t[keep], uv[keep]
    dt = np.median(np.diff(t))
    fs = 1.0 / dt
    grid = np.arange(t[0], t[-1], dt)
    return Signal(t=grid, x=np.interp(grid, t, uv), fs=fs, gaps=_find_gaps(t, 0.1)), {
        "fs": fs, "duration_s": float(t[-1] - t[0])}


# ---------------------------------------------------------------------------
# Interval streams (H10 RR, Verity Sense PPI)
# ---------------------------------------------------------------------------

def beats_from_intervals(intervals_s, anchor_host_t, bad=None, env_s=6.0, break_frac=0.5):
    """Rebuild beat times from a stream of intervals.

    Each interval ends at a beat. Summing intervals gives beat times with
    millisecond spacing accuracy; the host arrival time of each sample only
    anchors the sum (lower envelope, since arrival is always later).

    If the device skips a beat (seen on a real H10 while its ECG settles),
    every later beat of the sum is one interval early. Arrival times jitter
    by up to the notification period (~1 s on the H10, ~5 s batches on the
    Verity Sense), more than one interval, so single samples cannot reveal a
    skip. Instead the lower envelope of ``arrival - sum`` (rolling minimum
    over the next ``env_s`` s) is tracked: it only rises permanently when
    beats are missing. A rise above ``break_frac`` x the median interval
    starts a new, re-anchored segment; the boundary is reported as a gap.
    """
    iv = np.asarray(intervals_s, dtype=float)
    host = np.asarray(anchor_host_t, dtype=float)
    bad = np.zeros(len(iv), dtype=bool) if bad is None else np.asarray(bad, dtype=bool)
    if len(iv) == 0:
        return Beats(t=np.array([]))
    cum = np.cumsum(iv)
    lag = host - cum
    med = float(np.median(iv))
    w = max(3, int(round(env_s / med)))
    n = len(lag)
    # Forward window, held at full width at the end of the stream (a
    # shrinking window would let the minimum rise there and fake a skip).
    env = np.array([lag[min(i, max(0, n - w)): min(i, max(0, n - w)) + w].min() for i in range(n)])
    starts = [0]
    seg_min = env[0]
    for i in range(1, len(iv)):
        if env[i] - seg_min > break_frac * med:
            starts.append(i)
            seg_min = env[i]
        else:
            seg_min = min(seg_min, env[i])
    starts.append(len(iv))
    times, flags, gaps = [], [], []
    for a, b in zip(starts[:-1], starts[1:]):
        off = np.percentile(lag[a:b], 2.0)
        seg_t = cum[a:b] + off
        seg_bad = bad[a:b].copy()
        seg_bad[0] = True          # interval into a fresh segment is unknown
        if times:
            gaps.append((float(times[-1][-1]), float(seg_t[0])))
        times.append(seg_t)
        flags.append(seg_bad)
    return Beats(t=np.concatenate(times), gaps=gaps, bad=np.concatenate(flags))


def load_h10_rr(session_dir, t_start):
    d = read_csv(os.path.join(session_dir, H10_RR))
    b = beats_from_intervals(d["rr_ms"] / 1000.0, d["host_t"] - t_start)
    return b


def load_verity_ppi(session_dir, t_start):
    d = read_csv(os.path.join(session_dir, VERITY_PPI))
    flags = d["flags"].astype(int)
    contact_supported = (flags & 0x04) == 0
    bad = ((flags & 0x01) != 0) | (contact_supported & ((flags & 0x02) == 0))
    return beats_from_intervals(d["ppi_ms"] / 1000.0, d["host_t"] - t_start, bad=bad)


def analysis_start(session_dir, t_start):
    """End of the recorder's warm-up on the session clock (0 if none)."""
    meta = load_meta(session_dir)
    if "analysis_start_host_t" in meta:
        return max(0.0, float(meta["analysis_start_host_t"]) - t_start)
    return 0.0


def session_start(session_dir):
    """Session clock origin: ``meta.start_host_t`` or the earliest sample."""
    meta = load_meta(session_dir)
    if "start_host_t" in meta:
        return float(meta["start_host_t"])
    firsts = []
    for name in (RADAR_PHASE, H10_ECG, H10_RR, VERITY_PPI):
        p = os.path.join(session_dir, name)
        if os.path.exists(p):
            d = read_csv(p)
            if len(d.get("host_t", [])):
                firsts.append(np.nanmin(d["host_t"]))
    return min(firsts) if firsts else 0.0
