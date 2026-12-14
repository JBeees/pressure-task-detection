#!/usr/bin/env python3
"""Gambar Lampiran D: gabungan gambard1.py dan gambard2.py.

  Gambar D.1  mean IBI mentah radar per jendela (R1-R5), 5 panel.
              Membaca data/P0X<suffix>/live_predictions_gabungan.csv
              (fallback data/P0X). Keluaran: Gambar_D1.png, Gambar_D1.pdf, ibi_radar.csv
  Gambar D.2  balanced accuracy per subjek uji WESAD (LOSO), empat model.
              Nilai BA diambil dari BA_WESAD di bawah (diketik dari hasil
              wesad_hrv_loso.py). Keluaran: Gambar_D2.png, Gambar_D2.pdf

Pemakaian:
    python gambar_lampiran.py                 # kedua gambar, suffix _S1
    python gambar_lampiran.py --only d2       # hanya D.2 (tanpa data radar)
    python gambar_lampiran.py --only d1 --suffix _replay
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---- Gambar D.1
DATA_DIR = "data"
SUBJ = {"R1": "P04", "R2": "P06", "R3": "P07", "R4": "P08", "R5": "P09"}
N_BACA, N_KUIS = 35, 13
SOROT = {"R2": (14, 20, "transien 14–20"),
         "R3": (29, 35, "kenaikan 29–35"),
         "R5": (34, 35, "≈722 ms")}

# ---- Gambar D.2
SUBJEK_WESAD = ["S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "S10", "S11", "S13", "S14", "S15", "S16", "S17"]
BA_WESAD = {
    "Logistic regression": [0.667, 1, 1, 1, 0.719, 1, 1, 0.844, 0.947, 1, 1, 0.781, 0.853, 1, 0.921],
    "SVM":                 [0.567, 1, 1, 1, 0.719, 0.969, 0.733, 0.625, 0.895, 0.941, 1, 0.781, 0.882, 0.781, 1],
    "Random forest":       [0.600, 1, 1, 0.938, 0.625, 1, 0.967, 0.531, 0.895, 1, 1, 0.781, 0.765, 0.781, 0.938],
    "XGBoost":             [0.500, 1, 1, 1, 0.594, 1, 0.904, 0.688, 1, 1, 1, 0.781, 0.912, 0.781, 1],
}


def gambar_d1(suffix):
    rows = []
    for r, s in SUBJ.items():
        f = os.path.join(DATA_DIR, s + suffix)
        f = f if os.path.isdir(f) else os.path.join(DATA_DIR, s)
        d = pd.read_csv(os.path.join(f, "live_predictions_gabungan.csv"))
        b, k = d[d.block == "baca"], d[d.block != "baca"]
        if len(b) != N_BACA or len(k) != N_KUIS:
            print(f"[peringatan] {r}: jendela baca/kuis = {len(b)}/{len(k)} (harapan 35/13)")
        for j, v in enumerate(list(b.mean_ibi) + list(k.mean_ibi), 1):
            rows.append((r, j, float(v)))
    df = pd.DataFrame(rows, columns=["subjek", "jendela", "mean_ibi"])
    df.to_csv("ibi_radar.csv", index=False)
    print(df.groupby("subjek").size().to_string())

    fig, axes = plt.subplots(5, 1, figsize=(8, 10), sharex=True)
    for ax, r in zip(axes, SUBJ):
        d = df[df.subjek == r].sort_values("jendela")
        ax.axvspan(26, 48, color="0.5", alpha=0.10, lw=0)      # jendela yang diprediksi
        if r in SOROT:
            a, b_, _ = SOROT[r]
            ax.axvspan(a - 0.5, b_ + 0.5, color="tab:orange", alpha=0.25, lw=0)
        ax.plot(d.jendela, d.mean_ibi, color="tab:blue", lw=1.5, marker="o", ms=2.5)
        ax.axvline(35.5, color="k", ls="--", lw=1)             # batas baca | kuis
        ax.set_ylabel(f"{r}\nmean IBI (ms)")
        ax.grid(axis="y", alpha=0.3)
        if r in SOROT:
            a, b_, t = SOROT[r]
            ax.annotate(t, xy=((a + b_) / 2, 1), xycoords=("data", "axes fraction"),
                        xytext=(0, -4), textcoords="offset points",
                        ha="center", va="top", fontsize=8)
    axes[0].text(35.7, 1.02, "kuis →", transform=axes[0].get_xaxis_transform(), fontsize=8)
    axes[0].text(35.3, 1.02, "← baca", transform=axes[0].get_xaxis_transform(), fontsize=8, ha="right")
    axes[-1].set_xlabel("Nomor jendela")
    axes[-1].set_xlim(0.5, 48.5)
    axes[-1].set_xticks([1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 48])
    fig.tight_layout()
    fig.savefig("Gambar_D1.png", dpi=300)
    fig.savefig("Gambar_D1.pdf")
    plt.close(fig)
    print("Tersimpan: Gambar_D1.png, Gambar_D1.pdf, ibi_radar.csv")


def gambar_d2():
    x = np.arange(len(SUBJEK_WESAD))
    w = 0.2
    fig, ax = plt.subplots(figsize=(11, 4))
    for i, (m, v) in enumerate(BA_WESAD.items()):
        ax.bar(x + (i - 1.5) * w, v, w, label=m)
    ax.axhline(0.5, ls="--", color="k", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(SUBJEK_WESAD)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Subjek uji")
    ax.set_ylabel("Balanced accuracy")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.15), frameon=False)
    fig.tight_layout()
    fig.savefig("Gambar_D2.png", dpi=300)
    fig.savefig("Gambar_D2.pdf")
    plt.close(fig)
    print("Tersimpan: Gambar_D2.png, Gambar_D2.pdf")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suffix", default="_S1", help="akhiran folder data/P0X (bawaan _S1)")
    ap.add_argument("--only", choices=["d1", "d2"], help="buat satu gambar saja")
    a = ap.parse_args()
    plt.rcParams.update({"font.family": "serif", "font.size": 10})
    if a.only != "d2":
        gambar_d1(a.suffix)
    if a.only != "d1":
        gambar_d2()


if __name__ == "__main__":
    main()
