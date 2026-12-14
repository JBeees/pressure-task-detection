"""Pengecekan kualitas jendela radar sebelum prediksi.

ATURAN DITETAPKAN 27 Nov 2026. Jangan ubah angka di bawah setelah melihat hasil.
Kalau ingin ambang lain, catat sebagai percobaan baru dan laporkan keduanya.

CATATAN PERUBAHAN (27 Nov 2026): versi pertama memakai toleransi HR tetap 10 bpm dan
sudah dijalankan pada P04-P09. Toleransi HR kemudian diganti ke max(5 bpm, 10% x HR puncak)
mengikuti kriteria akurasi HR ANSI/AAMI EC13 / IEC 60601-2-27 (+-10% atau +-5 bpm, mana
yang lebih besar). Pada data yang ada, perubahan ini hanya menambah 1 jendela gagal dari 240
(kuis P09). Laporkan kedua versi.

Per jendela (default 180 s), hanya dari sinyal radar (Polar tidak dipakai):

  1. Konsistensi HR : |HR rata-rata jejak track_hr - HR puncak spektrum sinyal
                      fase gabungan (PCA) pada jendela yang sama|
                      <= max(QC_HR_TOL_MIN_BPM, QC_HR_TOL_FRAC * HR puncak)
  2. Fraksi IBI valid: IBI yang lolos nn_intervals / IBI yang terbentuk dari detak
                      di jendela >= QC_MIN_VALID_FRAC
  (Aturan "minimal 90 IBI valid" sudah ada di skrip lewat --min-beats * win,
   jadi tidak diulang di sini; jumlahnya hanya dicatat sebagai qc_n_ibi.)

Jendela yang gagal salah satu aturan: qc_ok = False. Jendela tidak diganti atau
diperbaiki, hanya ditandai (dan dibuang kalau skrip dijalankan dengan --qc).
Jendela yang tidak bisa dihitung (sinyal terlalu pendek, jejak HR kosong) dianggap gagal.
"""
import numpy as np
from scipy.signal import welch

QC_HR_TOL_MIN_BPM = 5.0       # batas bawah toleransi HR (bpm)
QC_HR_TOL_FRAC = 0.10         # 10% dari HR puncak spektrum
QC_MIN_VALID_FRAC = 0.60
HR_BAND_HZ = (1.0, 3.0)        # sama dengan hr_band di studylib.radar_beats
MIN_SIGNAL_S = 30.0            # sinyal minimal di jendela untuk menghitung puncak spektrum


def _need(info, key):
    if key not in info:
        raise KeyError(f"info dari SL.radar_beats tidak punya '{key}'. Kunci yang ada: {sorted(info)}")
    return np.asarray(info[key])


def spectral_hr(y, fs, band=HR_BAND_HZ):
    """HR (bpm) pada puncak spektrum Welch sinyal y di dalam pita band."""
    y = np.asarray(y, float)
    y = y - y.mean()
    f, p = welch(y, fs=fs, nperseg=min(len(y), int(60 * fs)), nfft=8192)
    m = (f >= band[0]) & (f <= band[1])
    return float(60.0 * f[m][np.argmax(p[m])])


def window_qc(info, nt, nibi, beats, w, win, fs=14.1):
    """QC satu jendela [w, w+win).

    info  : kamus kedua dari SL.radar_beats (harus berisi t_frames, f_track, tg, y)
    nt    : waktu akhir IBI yang lolos nn_intervals (seluruh rekaman sejauh ini)
    nibi  : IBI itu (satuan bebas; hanya jumlahnya yang dipakai)
    beats : waktu semua detak (sebelum nn_intervals): bt pada offline, committed pada real time
    """
    tf, ftrk = _need(info, "t_frames"), _need(info, "f_track")
    tg, y = _need(info, "tg"), _need(info, "y")
    beats, nt = np.asarray(beats, float), np.asarray(nt, float)

    m = (tf >= w) & (tf < w + win)
    hr_track = float(60.0 * np.mean(ftrk[m])) if m.any() else np.nan
    g = (tg >= w) & (tg < w + win)
    hr_peak = spectral_hr(y[g], fs) if g.sum() >= MIN_SIGNAL_S * fs else np.nan
    diff = hr_track - hr_peak

    n_beats = int(((beats >= w) & (beats < w + win)).sum())
    n_ibi = int(((nt >= w) & (nt < w + win)).sum())
    frac = min(n_ibi / max(n_beats - 1, 1), 1.0)

    tol = max(QC_HR_TOL_MIN_BPM, QC_HR_TOL_FRAC * hr_peak) if np.isfinite(hr_peak) else np.nan
    qc_hr = bool(np.isfinite(diff) and abs(diff) <= tol)
    qc_frac = bool(frac >= QC_MIN_VALID_FRAC)
    return {"qc_hr_track": hr_track, "qc_hr_peak": hr_peak, "qc_hr_diff": diff, "qc_hr_tol": tol,
            "qc_n_beats": n_beats, "qc_n_ibi": n_ibi, "qc_valid_frac": frac,
            "qc_pass_hr": qc_hr, "qc_pass_frac": qc_frac, "qc_ok": qc_hr and qc_frac}


def why(q):
    """Alasan singkat untuk dicetak."""
    r = []
    if not q["qc_pass_hr"]:
        r.append("HR jejak %.0f vs puncak %.0f bpm (batas %.1f)" % (q["qc_hr_track"], q["qc_hr_peak"], q["qc_hr_tol"]))
    if not q["qc_pass_frac"]:
        r.append("IBI valid %.0f%%" % (100 * q["qc_valid_frac"]))
    return "; ".join(r)
