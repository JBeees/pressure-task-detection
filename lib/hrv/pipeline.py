"""End-to-end processing of one recording session.

Radar heartbeat methods (all start from the MR60BHA2 phase stream):

    wpt      total phase -> WPT, cardiac band            -> peak detector
    wpt_hi   total phase -> WPT, harmonic band (SCG-like) -> AO detector (paper)
    bpf      total phase -> Butterworth 0.7-3 Hz          -> peak detector
    sensor   module's own "heart" phase                   -> peak detector

``wpt_hi`` is the closest analogue of the paper's rSCG: the paper keeps
7.8-18.75 Hz of a 200 Hz stream, which the ~15.7 Hz MR60BHA2 stream cannot
contain (Nyquist ~10 Hz), so the band above the respiratory harmonics up to
Nyquist is used instead.

Comparison sources, all against R peaks detected in the Polar H10 ECG:
the four radar methods, Polar Verity Sense PPI (PPG) and Polar H10 RR
(device-detected, a sanity check of the reference).
"""
import csv
import json
import os
from dataclasses import asdict, dataclass

import numpy as np

from . import dsp
from .compare import compare, ibi_series
from .verdict import assess
from .session import (H10_ECG, H10_RR, RADAR_PHASE, RADAR_VITALS, VERITY_PPI, Beats,
                      analysis_start, load_h10_ecg, load_h10_rr, load_radar,
                      load_verity_ppi, read_csv, session_start)

RADAR_METHODS = ("wpt", "wpt_hi", "bpf", "sensor")
SOURCES = RADAR_METHODS + ("verity_ppi", "h10_rr")
HRV_KEYS = ("meanNN", "meanHR", "SDNN", "RMSSD", "pNN50")

# Plausible delay of each source behind the ECG R peak (s). Nothing can
# precede the R peak: the mechanical (radar) and pulse (PPG) events trail it,
# and transport only adds delay. Radar: USB is a few ms and the mechanical
# event trails R by < 0.5 s (small negative slack for clock-fit error).
# Polar PPI/RR beat times are anchored to BLE notification arrival, which
# follows the beat by the device's detection delay (measured 1-1.7 s).
LAG_RANGE_S = {m: (-0.2, 1.0) for m in RADAR_METHODS}
LAG_RANGE_S.update({"verity_ppi": (0.0, 5.0), "h10_rr": (0.0, 3.0)})


@dataclass
class Config:
    wpt_band: tuple = (0.8, 3.5)
    wpt_hi_band: tuple = (2.0, None)      # None -> 0.9 x Nyquist
    wavelet: str = "db8"
    level: int = 6
    bpf_band: tuple = (0.7, 3.0)
    postprocess: bool = False             # Choudhary 2021 decision rules
    tolerance_s: float = 0.15             # beat matching tolerance
    nn_filter: str = "none"               # or "median20"
    skip_s: float = None                  # None -> end of warm-up from meta.json
    window_s: float = None
    step_s: float = None
    upsample_hz: float = 200.0
    plots: bool = True


def extract_radar(signals, cfg):
    """Heartbeat waveform per radar method, upsampled to ``cfg.upsample_hz``.

    Returns ``{method: (t, y, fs_up)}`` and WPT diagnostics."""
    total = signals["total"]
    fs = total.fs
    x = total.x - np.polyval(np.polyfit(total.t, total.x, 1), total.t)
    hi = cfg.wpt_hi_band[1] or 0.9 * fs / 2
    wpt, wpt_info = dsp.wpt_band(x, fs, cfg.wpt_band, cfg.wavelet, cfg.level)
    wpt_hi, wpt_hi_info = dsp.wpt_band(x, fs, (cfg.wpt_hi_band[0], hi), cfg.wavelet, cfg.level)
    raw = {
        "wpt": wpt,
        "wpt_hi": wpt_hi,
        "bpf": dsp.bandpass(x, fs, cfg.bpf_band),
        "sensor": signals["heart"].x - np.mean(signals["heart"].x),
    }
    out = {}
    for name, y in raw.items():
        yu, fs_up = dsp.upsample(y, fs, cfg.upsample_hz)
        tu = total.t[0] + np.arange(len(yu)) / fs_up
        out[name] = (tu, yu, fs_up)
    info = {"wpt": wpt_info, "wpt_hi": wpt_hi_info, "wpt_hi_band": (cfg.wpt_hi_band[0], hi)}
    return out, info


def detect_radar(waves, gaps, cfg):
    beats = {}
    for name, (t, y, fs) in waves.items():
        if name == "wpt_hi":
            bt = dsp.detect_ao(y, fs)
        else:
            bt = dsp.detect_peaks(y, fs)
        if cfg.postprocess:
            bt = dsp.postprocess(bt, y, fs)
        beats[name] = Beats(t=t[0] + bt, gaps=gaps)
    return beats


def run_session(session_dir, cfg=None, out_dir=None):
    """Process one session; write tables/figures to ``<session>/results``."""
    cfg = cfg or Config()
    out_dir = out_dir or os.path.join(session_dir, "results")
    os.makedirs(out_dir, exist_ok=True)
    t_start = session_start(session_dir)
    report = {"session": os.path.abspath(session_dir), "config": asdict(cfg)}

    if not os.path.exists(os.path.join(session_dir, H10_ECG)):
        raise FileNotFoundError("reference ECG (%s) is required" % H10_ECG)
    ecg, ecg_info = load_h10_ecg(session_dir, t_start)
    r_peaks = ecg.t[0] + dsp.pan_tompkins(ecg.x, ecg.fs)
    ref = Beats(t=r_peaks, gaps=ecg.gaps)
    report["ecg"] = dict(ecg_info, r_peaks=int(len(r_peaks)))

    sources, waves, wpt_info, radar_info = {}, {}, None, None
    if os.path.exists(os.path.join(session_dir, RADAR_PHASE)):
        try:
            signals, radar_info = load_radar(session_dir, t_start)
        except ValueError as e:      # e.g. radar never delivered data
            report["radar_error"] = str(e)
        else:
            waves, wpt_info = extract_radar(signals, cfg)
            sources.update(detect_radar(waves, signals["total"].gaps, cfg))
            report["radar"] = dict(radar_info, wpt_nodes=wpt_info["wpt"]["selected_nodes"],
                                   wpt_hi_nodes=wpt_info["wpt_hi"]["selected_nodes"],
                                   wpt_hi_band=wpt_info["wpt_hi_band"])
    if os.path.exists(os.path.join(session_dir, VERITY_PPI)):
        sources["verity_ppi"] = load_verity_ppi(session_dir, t_start)
    if os.path.exists(os.path.join(session_dir, H10_RR)):
        sources["h10_rr"] = load_h10_rr(session_dir, t_start)

    # Drop the warm-up: signals are filtered over the whole recording (so the
    # filters have settled), but only beats after ``skip`` are compared.
    skip = cfg.skip_s if cfg.skip_s is not None else analysis_start(session_dir, t_start)
    report["skip_s"] = skip
    ref = _after(ref, skip)
    sources = {k: _after(b, skip) for k, b in sources.items()}

    if "radar" in report:
        report["radar_diag"] = radar_diagnostics(session_dir, signals, ref, skip, t_start)

    results = {}
    for name in SOURCES:
        if name in sources:
            results[name] = compare(ref, sources[name], cfg.tolerance_s, cfg.nn_filter,
                                    cfg.window_s, cfg.step_s, LAG_RANGE_S[name])

    _write_tables(out_dir, ref, sources, results)
    report["results"] = {k: _jsonable(v) for k, v in results.items()}
    report["verdict"] = assess(json.loads(json.dumps(report, default=float)))
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(report, f, indent=2, default=float)

    if cfg.plots:
        from . import plots
        plots.session_figures(out_dir, ecg, ref, waves, sources, results, wpt_info, cfg)
    return report, results


def radar_diagnostics(session_dir, signals, ref, skip, t_start):
    """Does the radar see the heart at all? Spectral check plus the module's
    own vitals, over the analysed span (after the warm-up)."""
    from scipy.signal import welch

    out = {}
    _, ibi, ok = ibi_series(ref)
    if ok.sum() < 10:
        return out
    f_hr = 1.0 / float(np.median(ibi[ok]))
    out.update(ecg_hr_hz=f_hr, ecg_hr_bpm=60.0 * f_hr)
    for ch in ("total", "heart"):
        sig = signals[ch]
        x = sig.x[sig.t >= skip]
        if len(x) < 16 * sig.fs:
            continue
        f, p = welch(x - x.mean(), fs=sig.fs, nperseg=int(min(len(x), 32 * sig.fs)))
        band = (f > 0.8) & (f < 3.0)
        near = band & (np.abs(f - f_hr) < 0.08)
        if near.any():
            out["peak_ratio_" + ch] = float(p[near].max() / np.median(p[band]))
            out["peak_hz_" + ch] = float(f[band][np.argmax(p[band])])
    ratios = [out[k] for k in ("peak_ratio_total", "peak_ratio_heart") if k in out]
    if ratios:
        out["heart_peak_ratio"] = max(ratios)
    path = os.path.join(session_dir, RADAR_VITALS)
    if os.path.exists(path):
        v = read_csv(path)
        if len(v.get("host_t", [])):
            m = v["host_t"] - t_start >= skip
            for kind, col, key in (("HR", "v1", "module_hr_bpm"), ("BR", "v1", "module_br_rpm"),
                                   ("DI", "v2", "module_distance_cm")):
                sel = m & (v["kind"] == kind)
                vals = v[col][sel].astype(float)
                vals = vals[vals > 0]
                if len(vals):
                    out[key] = float(np.median(vals))
    return out


def _after(beats, t0):
    m = beats.t >= t0
    return Beats(t=beats.t[m], gaps=beats.gaps, bad=beats.bad[m])


def _jsonable(res):
    return {k: v for k, v in res.items() if k not in ("pairs", "shifted", "windows")}


def _write_tables(out_dir, ref, sources, results):
    with open(os.path.join(out_dir, "ibi_agreement.csv"), "w", newline="") as f:
        cols = ["n_pairs", "coverage_pct", "sensitivity_pct", "ppv_pct", "lag_s", "bias_ms",
                "sd_ms", "loa_low_ms", "loa_high_ms", "mae_ms", "mre_pct", "rmse_ms", "pearson_r"]
        w = csv.writer(f)
        w.writerow(["source"] + cols)
        for name, r in results.items():
            if "error" in r:
                continue
            a = dict(r["agreement"], coverage_pct=r["coverage_pct"],
                     sensitivity_pct=r["sensitivity_pct"], ppv_pct=r["ppv_pct"], lag_s=r["lag_s"])
            w.writerow([name] + [_fmt(a.get(c)) for c in cols])

    with open(os.path.join(out_dir, "hrv_metrics.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source", "span_start_s", "span_end_s", "n_nn"]
                   + list(HRV_KEYS) + ["ref_" + k for k in HRV_KEYS]
                   + ["abs_err_" + k for k in HRV_KEYS])
        for name, r in results.items():
            if "error" in r:
                continue
            w.writerow([name, _fmt(r["span_s"][0]), _fmt(r["span_s"][1]), r["hrv_test"]["n_nn"]]
                       + [_fmt(r["hrv_test"][k]) for k in HRV_KEYS]
                       + [_fmt(r["hrv_ref"][k]) for k in HRV_KEYS]
                       + [_fmt(r["hrv_abs_err"][k]) for k in HRV_KEYS])

    if any("windows" in r for r in results.values()):
        with open(os.path.join(out_dir, "hrv_windows.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["source", "t0_s", "t1_s"] + list(HRV_KEYS) + ["ref_" + k for k in HRV_KEYS])
            for name, r in results.items():
                for win in r.get("windows", []):
                    w.writerow([name, _fmt(win["t0"]), _fmt(win["t1"])]
                               + [_fmt(win["test"][k]) for k in HRV_KEYS]
                               + [_fmt(win["ref"][k]) for k in HRV_KEYS])

    for name, r in results.items():
        if "error" in r:
            continue
        t, ri, si = r["pairs"]
        with open(os.path.join(out_dir, "ibi_pairs_%s.csv" % name), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t_s", "ref_ibi_ms", "test_ibi_ms"])
            for row in zip(t, ri * 1000, si * 1000):
                w.writerow([_fmt(v) for v in row])

    # Lag-corrected interval series per source (web dashboard tachogram).
    for name, beats in [("ecg", ref)] + [(n, r["shifted"]) for n, r in results.items()
                                          if "shifted" in r]:
        t_end, ibi, ok = ibi_series(beats)
        with open(os.path.join(out_dir, "ibi_%s.csv" % name), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t_s", "ibi_ms", "valid"])
            for row in zip(t_end, ibi * 1000, ok.astype(int)):
                w.writerow([_fmt(row[0]), _fmt(row[1]), row[2]])

    with open(os.path.join(out_dir, "beats.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source", "t_s"])
        for t in ref.t:
            w.writerow(["ecg_r", _fmt(t)])
        for name, b in sources.items():
            for t in b.t:
                w.writerow([name, _fmt(t)])


def _fmt(v):
    if v is None:
        return ""
    if isinstance(v, (float, np.floating)):
        return "" if np.isnan(v) else "%.4f" % v
    return v
