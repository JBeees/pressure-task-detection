"""Synthetic session generator for testing the pipeline without hardware.

Writes the same files as ``record.py`` with realistic nuisances: device clocks
with offset and drift, USB/BLE arrival latency, dropped radar frames and a
radar dropout, 24-bit ECG frames, grouped RR notifications, PPI samples with
a few invalid flags. Ground-truth R peaks go to ``truth_r_peaks.csv``.

    python -m hrv.simulate sessions/SIM01 --duration 300
"""
import argparse
import csv
import json
import os

import numpy as np

from . import dsp
from .session import COLUMNS, H10_ECG, H10_RR, META, RADAR_PHASE, VERITY_PPI


def _write(path, name, rows):
    with open(os.path.join(path, name), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS[name])
        w.writerows(rows)


def make_session(out_dir, duration=180.0, seed=0, radar_fs=15.67, drop_rate=0.005,
                 cardiac_amp=0.12, noise=0.01):
    rng = np.random.default_rng(seed)
    os.makedirs(out_dir, exist_ok=True)
    host0 = 5000.0                    # time.monotonic() at session start
    f_resp = 0.25

    # Ground-truth heartbeats: RSA + slower LF modulation + beat jitter.
    r_peaks, t = [], 0.7
    while t < duration + 1.0:
        r_peaks.append(t)
        t += 60.0 / 66.0 * (1 + 0.05 * np.sin(2 * np.pi * f_resp * t)
                            + 0.03 * np.sin(2 * np.pi * 0.09 * t)) + rng.normal(0, 0.01)
    r_peaks = np.array(r_peaks)

    # --- Polar H10 ECG: 130 Hz device clock, 73-sample frames ---------------
    fs_ecg = 130.0 * (1 + 40e-6)                         # true rate on host clock
    tau = 0.2 + np.arange(int((duration - 0.4) * fs_ecg)) / fs_ecg
    ecg = 80 * np.sin(2 * np.pi * 0.2 * tau) + rng.normal(0, 12, len(tau))
    for r in r_peaks:
        d = tau - r
        ecg += 1100 * np.exp(-0.5 * (d / 0.011) ** 2) - 250 * np.exp(-0.5 * ((d - 0.03) / 0.01) ** 2)
        ecg += 220 * np.exp(-0.5 * ((d - 0.30) / 0.045) ** 2)
    rows = []
    dev0 = 8.123e8
    for s in range(0, len(tau) - 73, 73):
        n = 73
        last = tau[s + n - 1]
        ts_ns = int((dev0 + (s + n - 1) / 130.0) * 1e9)
        arrival = host0 + last + 0.03 + rng.exponential(0.02)
        for j in range(n):
            rows.append([f"{arrival:.6f}", ts_ns, j, n, int(round(ecg[s + j]))])
    _write(out_dir, H10_ECG, rows)

    # --- Polar H10 RR (HR service), notified once per second ---------------
    rows = []
    for a, b in zip(r_peaks[:-1], r_peaks[1:]):
        rr = round((b - a) * 1024) * 1000.0 / 1024
        rows.append([f"{host0 + np.ceil(b) + 0.05:.6f}", int(round(60000 / rr)), f"{rr:.3f}"])
    _write(out_dir, H10_RR, rows)

    # --- Polar Verity Sense PPI: pulse arrival trails R by ~250 ms ---------
    pulses = r_peaks + 0.25 + 0.01 * np.sin(2 * np.pi * f_resp * r_peaks) + rng.normal(0, 0.005, len(r_peaks))
    rows = []
    for a, b in zip(pulses[:-1], pulses[1:]):
        ppi = int(round((b - a) * 1000))
        flags = 0b010 | (1 if rng.random() < 0.02 else 0)
        rows.append([f"{host0 + b + 1.2 + rng.uniform(0, 0.3):.6f}", 0, 0, 1,
                     int(round(60000 / ppi)), ppi, 10, flags])
    _write(out_dir, VERITY_PPI, rows)

    # --- MR60BHA2 phase stream ---------------------------------------------
    tk = 0.1 + np.arange(int((duration - 0.2) * radar_fs)) / radar_fs
    resp = 1.2 * np.sin(2 * np.pi * f_resp * tk) + 0.25 * np.sin(4 * np.pi * f_resp * tk + 0.6)
    card = np.zeros_like(tk)
    for r in r_peaks:
        d = tk - (r + 0.12)                                # mechanical delay
        card += cardiac_amp * np.exp(-0.5 * (d / 0.10) ** 2)
        burst = d > 0
        card[burst] += 0.5 * cardiac_amp * np.exp(-d[burst] / 0.08) * np.sin(2 * np.pi * 5.0 * d[burst])
    drift = np.cumsum(rng.normal(0, 0.002, len(tk)))
    total = resp + card + drift + rng.normal(0, noise, len(tk))
    heart = dsp.bandpass(card + rng.normal(0, noise, len(tk)), radar_fs, (0.8, 2.0))
    breath = dsp.bandpass(resp, radar_fs, (0.1, 0.6))

    keep = rng.random(len(tk)) > drop_rate
    keep[(tk > duration * 0.5) & (tk < duration * 0.5 + 2.0)] = False   # 2 s dropout
    rows = []
    for k in np.where(keep)[0]:
        # Real MR60BHA2 output timing: frames in pairs, gaps alternate ~52/75 ms.
        sched = -0.0118 if k % 2 else 0.0
        dev_us = int(((tk[k] * (1 + 30e-6)) + 55.0 + sched + rng.uniform(0, 0.0015)) * 1e6)
        host = host0 + tk[k] + 0.003 + rng.exponential(0.002)
        rows.append([f"{host:.6f}", dev_us, k % 65536,
                     f"{total[k]:.6g}", f"{breath[k]:.6g}", f"{heart[k]:.6g}"])
    _write(out_dir, RADAR_PHASE, rows)

    with open(os.path.join(out_dir, "truth_r_peaks.csv"), "w") as f:
        f.write("t_s\n" + "\n".join("%.6f" % r for r in r_peaks) + "\n")
    with open(os.path.join(out_dir, META), "w") as f:
        json.dump({"subject": "SIM", "start_host_t": host0, "synthetic": True,
                   "duration_s": duration, "seed": seed}, f, indent=2)
    return r_peaks


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out_dir")
    ap.add_argument("--duration", type=float, default=180.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    make_session(a.out_dir, a.duration, a.seed)
    print("synthetic session written to", a.out_dir)


if __name__ == "__main__":
    main()
