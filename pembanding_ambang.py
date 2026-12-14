"""Pembanding sederhana: ambang tunggal pada skor-z mean IBI (Subbab 3.4.7).

Masukan:
  features_180s.csv                                  (keluaran wesad_hrv_loso.py)
  data/P0N_replay/live_predictions_gabungan.csv dan calib_live.json
Jalankan dari folder radar-h10-study:
  uv run python pembanding_ambang.py /path/ke/features_180s.csv
"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score

WESAD = sys.argv[1] if len(sys.argv) > 1 else "processed_wesad/features_180s.csv"
SUBJEK = ["P04", "P06", "P07", "P08", "P09"]  # R1-R5
WARM, CUT = 20, 25  # 20 jendela acuan; 25 jendela pertama dibuang

def cari_ambang(z, y):
    """Ambang dengan balanced accuracy tertinggi; prediksi tugas bila z < ambang."""
    u = np.unique(z)
    kandidat = np.r_[u[0] - 1, (u[1:] + u[:-1]) / 2, u[-1] + 1]
    skor = np.array([balanced_accuracy_score(y, (z < t).astype(int)) for t in kandidat])
    terbaik = kandidat[skor >= skor.max() - 1e-12]
    return terbaik[len(terbaik) // 2]

def metrik(y, p):
    return {"BA": balanced_accuracy_score(y, p), "F1": f1_score(y, p, average="macro", zero_division=0),
            "sens": (p[y == 1] == 1).mean(), "spes": (p[y == 0] == 0).mean()}

def ringkas(nama, baris):
    t = pd.DataFrame(baris).set_index("subjek")
    print(f"\n=== {nama} ===")
    print(t.round(3).to_string())
    print("rata-rata:", t.mean().round(3).to_dict())
    print("SD       :", t.std(ddof=0).round(3).to_dict())

# WESAD: skor-z per subjek, sama dengan --norm calib-s
d = pd.read_csv(WESAD).sort_values(["subject", "t"])
bagian = []
for s, g in d.groupby("subject"):
    acuan = g["mean_ibi"].iloc[:WARM]
    g = g.assign(z=(g["mean_ibi"] - acuan.mean()) / (acuan.std() + 1e-9))
    bagian.append(g.iloc[CUT:])
d = pd.concat(bagian)
print("jendela WESAD:", len(d), "(harus 487)")

# WESAD LOSO: ambang dicari dari 14 subjek latih
baris, ambang = [], []
for s in sorted(d["subject"].unique()):
    latih, uji = d[d["subject"] != s], d[d["subject"] == s]
    t = cari_ambang(latih["z"].to_numpy(), latih["label"].to_numpy())
    ambang.append(t)
    p = (uji["z"].to_numpy() < t).astype(int)
    baris.append({"subjek": f"S{s}", **metrik(uji["label"].to_numpy(), p)})
ringkas("WESAD LOSO, ambang mean IBI", baris)
print(f"rentang ambang antarlipatan: {min(ambang):.2f} sampai {max(ambang):.2f}")

# Radar: satu ambang dari seluruh WESAD
t = cari_ambang(d["z"].to_numpy(), d["label"].to_numpy())
print(f"\nambang untuk radar: {t:.3f}")
baris, baris_lr = [], []
for nama in SUBJEK:
    folder = Path("data") / f"{nama}_S1"
    f = folder / "live_predictions_gabungan.csv"
    c = json.loads((folder / "calib_live.json").read_text())
    r = pd.read_csv(f).dropna(subset=["skor"])  # hanya jendela yang diprediksi model
    z = (r["mean_ibi"].to_numpy() - c["mu"]["mean_ibi"]) / c["sd"]["mean_ibi"]
    y = r["label"].to_numpy().astype(int)
    baris.append({"subjek": nama, **metrik(y, (z < t).astype(int))})
    baris_lr.append({"subjek": nama, **metrik(y, r["pred"].to_numpy().astype(int))})
ringkas("Radar, ambang mean IBI", baris)
ringkas("Radar, logistic regression (dari berkas prediksi)", baris_lr)
