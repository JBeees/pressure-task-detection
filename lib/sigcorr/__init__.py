"""Radar (Seeed MR60BHA2) vs Polar H10: signal correlation and radar HRV.

Builds on the ``hrv`` package (frozen copy in lib/hrv) (session
format, loaders, Pan-Tompkins, beat matching, HRV metrics) instead of copying
it; this package adds

* correlation.py  does the radar carry the ECG heartbeat at all?
                  (R-locked ensemble average vs surrogates, phase locking,
                  spectral HR agreement)
* radar_hrv.py    radar-only beat extraction aimed at H10-like HRV
                  (respiration-harmonic cancellation, HR tracking,
                  tracked-band beat picking, signal-quality gating)
* analysis.py     one session end-to-end -> tables, figures, summary
"""
# Frozen copy for the radar-h10-study (2026-10-14). The sibling package
# lib/hrv is imported directly; scripts put lib/ on sys.path.
