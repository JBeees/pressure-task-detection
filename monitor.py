#!/usr/bin/env python3
"""Pemantau CPU dan memori selama sesi rekam. Tanpa dependensi (membaca /proc, Linux).

Jalankan SEBELUM perekam, app kuis, dan live_radar.py, biarkan sampai semua selesai, lalu Ctrl-C:
    python3 monitor.py                       # sampel tiap 5 s -> monitor.csv
    python3 monitor.py --interval 5 --out data/P10/monitor.csv

Kolom CPU per kelompok dalam % satu inti (2 inti: maks 200). cpu_sys dalam % seluruh CPU (maks 100).
RSS peramban dijumlah antarproses sehingga memori bersama terhitung ganda (angka sedikit tinggi).
"""
import argparse, csv, os, time

GROUPS = {
    "rec":     ("rec_stress.py", "run_rec.py"),
    "live":    ("live_radar.py",),
    "server":  ("server.py",),
    "browser": ("firefox", "chrome", "chromium", "brave", "librewolf"),
}
TICK = os.sysconf("SC_CLK_TCK")
PAGE = os.sysconf("SC_PAGE_SIZE")


def sys_cpu():
    with open("/proc/stat") as f:
        v = [int(x) for x in f.readline().split()[1:]]
    idle = v[3] + v[4]
    return sum(v), idle


def meminfo():
    d = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, val = line.split(":")
            d[k] = int(val.split()[0]) / 1024.0    # MB
    return d["MemTotal"] - d["MemAvailable"], d["SwapTotal"] - d["SwapFree"]


def scan():
    """{kelompok: (jumlah ticks CPU, jumlah RSS byte)} dan pid yang dihitung."""
    out = {g: [0, 0] for g in GROUPS}
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                cmd = f.read().replace(b"\0", b" ").decode("utf-8", "ignore")
            if not cmd:
                continue
            grp = None
            for g, keys in GROUPS.items():
                if any(k in cmd for k in keys):
                    grp = g
                    break
            if grp is None or "monitor.py" in cmd:
                continue
            with open(f"/proc/{pid}/stat") as f:
                s = f.read()
            rest = s[s.rindex(")") + 2:].split()
            ticks = int(rest[11]) + int(rest[12])          # utime + stime
            with open(f"/proc/{pid}/statm") as f:
                rss = int(f.read().split()[1]) * PAGE
            out[grp][0] += ticks
            out[grp][1] += rss
        except (OSError, ValueError, IndexError):
            continue
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=float, default=5.0)
    ap.add_argument("--out", default="monitor.csv")
    a = ap.parse_args()

    cols = ["wall", "t_s", "cpu_sys", "mem_used_mb", "swap_used_mb"]
    for g in GROUPS:
        cols += [f"{g}_cpu", f"{g}_rss_mb"]
    rows = []
    t0 = time.monotonic()
    tot0, idle0 = sys_cpu()
    prev = scan()
    tprev = time.monotonic()
    print(f"memantau tiap {a.interval:.0f} s -> {a.out} (Ctrl-C untuk berhenti)", flush=True)
    try:
        with open(a.out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(cols)
            while True:
                time.sleep(a.interval)
                now = time.monotonic()
                dt = now - tprev
                tot1, idle1 = sys_cpu()
                cur = scan()
                used, swap = meminfo()
                row = [time.strftime("%H:%M:%S"), round(now - t0, 1),
                       round(100.0 * (1 - (idle1 - idle0) / max(tot1 - tot0, 1)), 1),
                       round(used), round(swap)]
                for g in GROUPS:
                    dticks = max(cur[g][0] - prev[g][0], 0)
                    row += [round(100.0 * dticks / TICK / dt, 1), round(cur[g][1] / 1048576)]
                w.writerow(row)
                f.flush()
                rows.append(row)
                tot0, idle0, prev, tprev = tot1, idle1, cur, now
    except KeyboardInterrupt:
        pass
    if rows:
        print("\nringkasan (rata-rata / maks):")
        for i, c in enumerate(cols):
            if i < 2:
                continue
            v = [r[i] for r in rows]
            print(f"  {c:16s} {sum(v) / len(v):8.1f} / {max(v):8.1f}")


if __name__ == "__main__":
    main()
