#!/usr/bin/env python3
"""Sesi radar saja -> jendela berformat WESAD (kolom & fitur sama dengan wesad_hrv_loso.py).

    python analyze_radar.py "data/*/*S2_*"          # default: jendela 180 s, langkah 30 s

Menulis <sesi>/analysis/features_<win>s.csv dengan kolom:
subject, label, cls, orig, is_base, t, vfrac, mean_ibi, ibi_slope, rsa_lnhf, session, block
Label: baca=0 (orig 1, is_base) ; kurang7/campur/kurang13=1 (orig 2, cls 2); r & jeda dibuang.
IBI = NN radar (studylib.nn_intervals). t = detik sejak awal sesi (jam sesi itu sendiri).
"""
import argparse, os, re, sys
import numpy as np, pandas as pd
from scipy.signal import welch, detrend
from scipy.integrate import trapezoid

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))
import studylib as SL                                  # noqa: E402
from platform_io import expand_paths                   # noqa: E402
from hrv.session import session_start                  # noqa: E402
from analyze_session import session_info               # noqa: E402

BLOCKS = {"baca": (0, 0, 1), "kurang7": (1, 2, 2), "campur": (1, 2, 2), "kurang13": (1, 2, 2), "kurang17": (1, 2, 2),
          "stres": (1, 2, 2)}  # label, cls, orig


def features(t, x):
    """Sama dengan features() di wesad_hrv_loso.py (x dalam ms)."""
    if len(x) < 10:
        return None
    grid = np.arange(t[0], t[-1], 0.25)
    if len(grid) < 16:
        return None
    xi = detrend(np.interp(grid, t, x))
    f, p = welch(xi, fs=4, window="hann", nperseg=len(xi))
    m = (f >= 0.15) & (f < 0.40)
    return {"mean_ibi": x.mean(), "ibi_slope": np.polyfit(t, x, 1)[0],
            "rsa_lnhf": np.log(trapezoid(p[m], f[m]) + 1e-12)}


def analyse(d, win, step, settle, min_beats, merge=True):
    info = session_info(d)
    sid = int(re.sub(r"\D", "", str(info.get("participant"))) or -1)
    t0s = session_start(d)
    blocks = [b for b in SL.blocks_from_events(SL.load_events(d, t0s)) if b[0] in BLOCKS]
    if not blocks:
        raise ValueError("tidak ada blok berlabel di events.csv")
    if merge:   # tiga tes hitung -> satu blok stres kontinu (~9 menit)
        st = [b for b in blocks if BLOCKS[b[0]][0] == 1]
        if len(st) > 1:
            gaps = [round(b[1] - a[2], 1) for a, b in zip(st, st[1:])]
            if max(gaps) > 5:
                print(f"  peringatan: jeda antar tes {gaps} s (> 5 s), jendela melintasi jeda")
            blocks = [b for b in blocks if BLOCKS[b[0]][0] == 0] + [("stres", st[0][1], st[-1][2])]
            blocks.sort(key=lambda b: b[1])
    t, A, C = SL.load_tiles(d, t0s)
    beats, _ = SL.radar_beats(t, A, C)
    nt, nibi = SL.nn_intervals(beats)
    nibi = nibi * 1000.0
    rows = []
    for name, b0, b1 in blocks:
        lab, cls, orig = BLOCKS[name]
        w = b0 + settle
        while w + win <= b1 + 1.0:
            m = (nt >= w) & (nt < w + win)
            nb = int(((beats >= w) & (beats < w + win)).sum())
            if m.sum() >= min_beats * win:
                ft = features(nt[m], nibi[m])
                if ft:
                    rows.append({"subject": sid, "label": lab, "cls": cls, "orig": orig,
                                 "is_base": name == "baca", "t": w, "vfrac": m.sum() / max(nb - 1, 1),
                                 **ft, "session": os.path.basename(d), "block": name})
            w += step
    out = os.path.join(d, "analysis")
    os.makedirs(out, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, f"features_{int(win)}s.csv"), index=False)
    return sid, len(df), int(df["label"].sum()) if len(df) else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions", nargs="+")
    ap.add_argument("--win", type=float, default=180)
    ap.add_argument("--step", type=float, default=30)
    ap.add_argument("--settle", type=float, default=0.0, help="detik awal blok yang dibuang (0 = seperti WESAD)")
    ap.add_argument("--min-beats", type=float, default=0.5, help="min IBI valid per detik jendela")
    ap.add_argument("--no-merge", action="store_true", help="jangan gabung tiga tes hitung")
    a = ap.parse_args()
    for d in expand_paths(a.sessions):
        if not os.path.exists(os.path.join(d, "events.csv")):
            continue
        try:
            s, n, n1 = analyse(d, a.win, a.step, a.settle, a.min_beats, not a.no_merge)
            print(f"P{s} {os.path.basename(d)}: {n} jendela (label1={n1}, label0={n - n1})")
        except Exception as e:                          # noqa: BLE001
            print(f"{d}: GAGAL {e}")


if __name__ == "__main__":
    main()
