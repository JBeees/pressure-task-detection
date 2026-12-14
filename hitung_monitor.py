"""Ringkasan beban komputer dari monitor.csv per periode (jam monitor t_s).
Pakai: python hitung_monitor.py monitor.csv [nama:awal:akhir ...]
Bawaan: baseline:336:1419 kuis:1495:2036  (t_s, detik sejak monitor menyala)
"""
import sys
import pandas as pd

KOL = ["cpu_sys", "rec_cpu", "live_cpu", "mem_used_mb", "swap_used_mb",
       "rec_rss_mb", "live_rss_mb", "browser_cpu", "browser_rss_mb"]

def main():
    path = sys.argv[1]
    spec = sys.argv[2:] or ["baseline:336:1419", "kuis:1495:2036"]
    df = pd.read_csv(path)
    rows = []
    for s in spec:
        nama, a, b = s.split(":")
        d = df[(df.t_s >= float(a)) & (df.t_s <= float(b))]
        r = {"periode": nama, "awal": a, "akhir": b, "n_sampel": len(d)}
        for k in KOL:
            r[k + "_rata"] = round(d[k].mean(), 2)
            r[k + "_maks"] = round(d[k].max(), 2)
        r["live_cpu_p95"] = round(d.live_cpu.quantile(0.95), 2)
        r["cpu_sys_p95"] = round(d.cpu_sys.quantile(0.95), 2)
        # sampel saat live menghitung (lonjakan) vs menganggur
        aktif = d[d.live_cpu > 10]
        r["n_live_aktif"] = len(aktif)
        r["cpu_sys_saat_live_aktif"] = round(aktif.cpu_sys.mean(), 2) if len(aktif) else None
        rows.append(r)
    out = pd.DataFrame(rows).set_index("periode").T
    pd.set_option("display.width", 200, "display.max_rows", 200)
    print(out)
    out.to_csv("ringkasan_monitor.csv")
    print("\ntersimpan: ringkasan_monitor.csv")

if __name__ == "__main__":
    main()
