#!/usr/bin/env python3
"""Pre-session check of the radar kit (read-mostly, flash is never touched).

    python firmware/check_radar.py                 # from the study folder
    python firmware/check_radar.py --collection    # + 6 s collection-rate test
    python firmware/check_radar.py --port COM5     # Windows (auto-detected if omitted)

Checks, through the study ESP32 firmware (firmware/esp32):
  1. normal frames arrive (PH phase, DI distance) -> radar app runs at the baud
     the ESP32 firmware expects (460800);
  2. CMD,VER answers 04 01 06 0C (Seeed v1.6.12, the patched image keeps it);
  3. --collection: CMD,ON for 6 s gives ~14 A/C pairs/s, then CMD,OFF and normal
     frames resume.
Exit code 0 only if every requested check passes.
"""
import argparse
import collections
import os
import sys
import time

import serial

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib"))
from platform_io import find_xiao_ports  # noqa: E402

EXPECTED_VERSION = "0401060C"


def lines(s, seconds):
    t = time.time()
    while time.time() - t < seconds:
        raw = s.readline()
        if raw:
            yield raw.decode(errors="replace").strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port")
    ap.add_argument("--collection", action="store_true")
    a = ap.parse_args()
    port = a.port or (find_xiao_ports() + [None])[0]
    if not port:
        sys.exit("FAIL: no XIAO serial port found (USB cable with data lines? Linux: user in 'dialout')")
    print("port:", port)
    s = serial.Serial(port, 115200, timeout=0.3)
    ok = True

    c = collections.Counter(l.split(",")[0] for l in lines(s, 5) if l)
    print(f"[1] frames in 5 s: PH {c['PH']}, DI {c['DI']}, RW {c['RW']}")
    if c["DI"] < 20:
        ok = False
        print("    FAIL: no radar reports. If the radar still runs the stock 115200 app, the "
              "ESP32 firmware (460800) cannot read it: see firmware/README.md.")
    elif c["PH"] < 30:
        print("    note: link OK, but no person detected (phase frames need someone at 0.4-1.5 m)")

    s.reset_input_buffer()
    s.write(b"CMD,VER\n")
    ver = None
    for l in lines(s, 4):
        if l.startswith("RW,") and l.split(",")[3] == "FFFF":
            ver = l.split(",")[5]
            break
        if l.startswith("# rejected"):
            print("    ", l)
    print(f"[2] radar version: {ver}")
    if ver != EXPECTED_VERSION:
        ok = False
        print("    FAIL: expected 0401060C (v1.6.12). No reply = ESP32 firmware without the CMD path.")

    if a.collection and ok:
        s.reset_input_buffer()
        s.write(b"CMD,ON\n")
        t0, a_frames = time.time(), 0
        try:
            for l in lines(s, 6):
                if l.startswith("RW,") and l.split(",")[3] == "0A32":
                    a_frames += 1
        finally:
            s.write(b"CMD,OFF\n")
        rate = a_frames / (time.time() - t0)
        resumed = None
        t1 = time.time()
        for l in lines(s, 6):                 # normal reports come back within a few s
            if l.startswith(("PH,", "DI,")):
                resumed = time.time() - t1
                break
        print(f"[3] collection: {rate:.1f} A/C pairs/s; normal frames after OFF: "
              + (f"yes, after {resumed:.1f} s" if resumed is not None else "NO (6 s)"))
        if rate < 12 or resumed is None:
            ok = False
            print("    FAIL: expected ~14 pairs/s (460800-baud radar app) and normal frames after OFF")
    print("OK" if ok else "NOT READY")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
