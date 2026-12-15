# Deteksi Real-Time Kondisi Tugas Bertekanan dari IBI Radar MR60BHA2

Kode pendamping skripsi **"Implementasi Deteksi Real-Time Kondisi Tugas Bertekanan Berbasis Inter-Beat Interval dari Radar Gelombang Milimeter MR60BHA2"** oleh Muhammad Arif Rifki (NIM 235150200111066), Program Studi Teknik Informatika,
Fakultas Ilmu Komputer, Universitas Brawijaya, 2026.
Pembimbing: Eko Sakti Pramukantoro, S.Kom., M.Kom., Ph.D.
Alurnya: model *logistic regression* dilatih pada IBI EKG dataset WESAD dengan validasi
leave-one-subject-out (LOSO), lalu diuji secara real time pada IBI yang diekstraksi dari data mentah
radar gelombang milimeter Seeed MR60BHA2 (*collection mode*). Tidak ada sensor referensi pada
perekaman radar, sehingga hasil radar bersifat **eksploratif** (lima subjek, satu skenario tugas).


## Isi repositori

| Bagian | Berkas |
|---|---|
| Perekaman radar | `run_rec.py` (S2_baseline), `rec_stress.py` (S2_kuis), `rec_common.py`, `run_session.py`, `protocols.py`, `polar_ppg.py` |
| Aplikasi kuis hitung | `Aplikasi Hitung/` (`server.py`, `index.html`, bahan bacaan, suara jawaban salah) |
| Ekstraksi fitur dan uji real time | `analyze_radar.py`, `analyze_session.py`, `qc_radar.py`, `live_radar.py` |
| Pelatihan WESAD | `wesad_hrv_loso.py` |
| Paket hasil Bab 5 | `live_package.py`, `pembanding_ambang.py`, `xai_package.py`, `analisis_AFG.py` |
| Gambar dan beban komputer | `gambar_lampiran.py`, `monitor.py`, `hitung_monitor.py` |
| Pustaka pengolahan sinyal | `lib/` (`studylib.py`, `platform_io.py`, `hrv/`, `sigcorr/`) |
| Firmware | `firmware/` (lihat Atribusi) |

Skrip sengaja diletakkan datar di root karena saling meng-impor dan memuat `lib/` lewat jalur relatif.

## Pemetaan subjek

| Naskah | Folder | Keterangan |
|---|---|---|
| R1–R5 | `P04`, `P06`, `P07`, `P08`, `P09` | diuji dengan rekaman yang dialirkan ulang |
| R6 | `P11` | mode langsung (`--watch`) |
| S2–S17 (tanpa S1, S12) | `WESAD/` | 15 subjek WESAD |

Satu subjek memiliki dua sesi: `S2_baseline` (2 menit duduk diam, 20 menit membaca, 1 menit jeda)
dan `S2_kuis` (tiga tes hitung × 3 menit). Label: membaca = tanpa tekanan, tes hitung = tugas bertekanan.

## Persyaratan

- Python `3.14.10`, dikelola dengan [uv](https://docs.astral.sh/uv/).
- Perekaman: radar MR60BHA2 + XIAO ESP32-C6 dengan firmware 460800 baud, subjek duduk 40–60 cm dari radar.
- `monitor.py` hanya berjalan di Linux (membaca `/proc`).
- Dataset [WESAD](https://archive.ics.uci.edu/dataset/465/wesad+wearable+stress+and+affect+detection) harus diunduh sendiri ke `WESAD/`.

```bash
uv sync          # memasang dependensi dari pyproject.toml dan uv.lock
```
Perintah di bawah dijalankan dengan `uv run` dari root repositori. Versi tepat paket tercatat di `uv.lock`.

## Alur reproduksi

Semua perintah dijalankan dari root repositori.

### 1. Firmware (sekali per perangkat)
Lihat `firmware/README.md`. Image firmware Seeed v1.6.12 tidak disertakan; unduh dari Seeed lalu
bangun patch baud 115200 → 460800 dengan alat dari akkauppi.

### 2. Perekaman dan deteksi real time
```bash
cp participants.example.csv participants.csv     # isi ID samaran dan consent = yes
uv run run_rec.py --participant P04 --no-polar   # sesi S2_baseline
uv run "Aplikasi Hitung/server.py"               # aplikasi kuis (port 8000)
uv run rec_stress.py --no-polar                  # pengendali rekam S2_kuis (port 8001)
```
Lalu buka aplikasi kuis (`Aplikasi Hitung/index.html`) dan jalankan tiga tes hitung. Keluaran di `data/<ID>/`.
Polar Verity Sense hanya opsional sebagai pembanding dan tidak dipakai di skripsi (`--no-polar`).

`live_radar.py` memprediksi tiap 30 detik dan memakai model dari langkah 3, jadi latih model lebih dulu.
Ada dua cara menjalankannya.

**a. Mode `--watch` (selagi perekaman berlangsung).** Jalankan di terminal terpisah **sebelum** perekam
dan biarkan berjalan. Skrip hanya membaca folder peserta: ia menunggu sesi baseline muncul, memprosesnya
(kalibrasi dari 20 jendela baca pertama, disimpan ke `calib_live.json`), lalu menunggu sesi kuis dan
memprosesnya dengan kalibrasi yang sama.
```bash
# terminal 1: pantau
uv run live_radar.py --watch data/P11 --lag 0 --buf 0 \
    --model processed_wesad/model_LogReg_180s.joblib
# terminal 2: rekam seperti di atas (run_rec.py, server.py, rec_stress.py)
```
Prediksi pertama keluar pada jendela ke-26 (menit ke-15,5 sejak sesi baca dimulai). Sesi dianggap selesai
jika tidak ada data baru selama 30 detik (`--idle`). Pada tahap ini hasil `--watch` diuji hanya pada satu
subjek (R6).

**b. Mode `--replay` (setelah perekaman selesai).** Memproses sesi baseline lalu kuis yang sudah ada di
folder peserta, dengan data dilepas mengikuti jam rekaman. Dipakai untuk R1 sampai R5; perintah lengkap dan
penjelasan opsinya ada di langkah 4.
```bash
uv run live_radar.py --replay data/P04 --speed 1 --lag 0 --buf 0 \
    --model processed_wesad/model_LogReg_180s.joblib
```

### 3. Pelatihan model WESAD (Subbab 5.1)
```bash
uv run wesad_hrv_loso.py --data-dir WESAD --out-dir processed_wesad \
    --norm calib-s --ctx 10 --windows 180 --step 30 --save-model LogReg
```
Menghasilkan `processed_wesad/features_180s.csv`, tabel kinerja LOSO, dan `model_LogReg_180s.joblib`.
Model tiga fitur (tanpa rata-rata kausal, Tabel D.8) dibuat dengan `--ctx ""`.

### 4. Uji real time pada radar (Subbab 5.2)
Jalankan pada salinan folder peserta agar keluaran tidak menimpa data asli:
```bash
cp -r data/P04 data/P04_S1
uv run live_radar.py --replay data/P04_S1 --speed 1 --lag 0 --buf 0 \
    --model processed_wesad/model_LogReg_180s.joblib
```
- `--speed 1`: data dilepas mengikuti jam rekaman (real time). `--speed 0`: tanpa pacing.
- `--lag 0`: tanpa jeda tambahan.
- `--buf 0`: rantai pengolahan dijalankan ulang dari awal sesi, seperti pada naskah (Subbab 4.4.2).
  Nilai bawaan 240 s (buffer geser) memberi waktu komputasi yang konstan, tetapi bukan konfigurasi yang
  menghasilkan angka di Bab 5.
- Mode `--watch` saat perekaman dijelaskan di langkah 2.
- `--qc` tidak dipakai. Pemeriksaan kualitas tetap dicatat ke `live_qc_*.csv` tetapi tidak memengaruhi prediksi.

Keluaran per subjek: `calib_live.json` dan `live_predictions_gabungan.csv`.

### 5. Tabel dan gambar Bab 5
| Skrip | Menghasilkan |
|---|---|
| `wesad_hrv_loso.py` | Tabel 5.2–5.5 dan analisis sensitivitas hiperparameter (Tabel 5.15) |
| `live_package.py` | Subbab 5.2 (jumlah jendela, BA, sensitivitas, dinamika prediksi R1–R5) |
| `pembanding_ambang.py` | Tabel 5.17 (pembanding ambang tunggal mean IBI) |
| `xai_package.py` | XAI pada radar (Subbab 5.3.2) |
| `analisis_AFG.py` | analisis penyebab di Subbab 5.4.2 |
| `gambar_lampiran.py` | Gambar D.1 dan D.2 |
| `monitor.py` + `hitung_monitor.py` | Tabel 5.12 (beban komputer, R6) |

```bash
uv run live_package.py --speed 1
uv run pembanding_ambang.py processed_wesad/features_180s.csv
uv run xai_package.py --model processed_wesad/model_LogReg_180s.joblib
uv run analisis_AFG.py --replay-args "--speed 1 --lag 0 --buf 0"
uv run gambar_lampiran.py
```
`monitor.py` dijalankan sebelum perekam dan dihentikan dengan Ctrl-C; `hitung_monitor.py monitor.csv`
meringkasnya.

## Data

**Data radar, `participants.csv`, dan `monitor.csv` tidak disertakan**, karena berasal dari partisipan
manusia. Akibatnya Subbab 5.2–5.4, Tabel 5.12, serta sisi radar pada Tabel 5.17 tidak dapat diulang dari
repositori ini. Yang dapat diulang sepenuhnya dari data publik adalah pelatihan dan evaluasi WESAD (Subbab 5.1).
Kode ekstraksi dan seluruh parameter tersedia, sehingga hasil dapat diulang pada rekaman baru dengan
format folder yang sama (`radar_raw.csv`, `events.csv`, `session_info.json`).

## Batasan

- Lima subjek dengan satu skenario tugas; kelas tanpa tekanan seluruhnya berasal dari sesi baca dan kelas tugas dari sesi kuis (efek sesi tidak terpisah dari efek kelas).
- Tidak ada sensor referensi, jadi galat IBI radar tidak diukur.
- Mode langsung diuji pada satu subjek (R6). Pada R1–R5, rekaman dialirkan ulang setelah perekaman.
- Bukan alat medis dan tidak untuk diagnosis.

## Atribusi dan lisensi

- **Kode firmware** (`firmware/esp32/` dan alat patch baud) berasal dari
  [akkauppi/mr60bha2-internals](https://github.com/akkauppi/mr60bha2-internals) (lisensi MIT, commit `b4c42a8`).
  Lihat `THIRD_PARTY_NOTICES.md`. Firmware Seeed tidak disertakan.
- **Kode di `lib/`** dan kerangka perekaman (`run_session.py`, `analyze_session.py`, `protocols.py`,
  `PROTOCOL.md`, `tests/`) berasal dari dosen pembimbing/laboratorium dan diunggah dengan izin pemiliknya.
  Pemilik asal, proyek sumber, dan keterangan izin tercantum pada `THIRD_PARTY_NOTICES.md` bagian 3.
  Metode pengolahan radar pada `lib/` dibekukan per 14 Oktober 2026; perubahan satu-satunya oleh penulis
  dicatat di berkas yang sama.
- **Materi aplikasi kuis:** `salah.mpeg` dibuat oleh penulis. Bahan bacaan `Keanekaragaman-Hayati.pdf` adalah
  karya Yuliani, E.L., Heri, V., Bakara, D.O., Sammy, J., dan Ariesta, D.L. (2023), *Keanekaragaman Hayati – Pengenalan
  Materi untuk Pengembangan Kurikulum Merdeka dan Muatan Lokal Sekolah Dasar dan Sekolah Menengah Pertama di Kabupaten
  Kapuas Hulu*, CIFOR dan Yayasan Riak Bumi, Bogor, https://doi.org/10.17528/cifor/008808, berlisensi
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Berkas disertakan tanpa perubahan.
- **Dataset WESAD:** Schmidt dkk. (2018), *Introducing WESAD, a Multimodal Dataset for Wearable Stress and Affect Detection*, ICMI.
- **Kode tulisan penulis:** lisensi MIT, lihat `LICENSE`. Lisensi ini hanya berlaku untuk kode tulisan penulis.
  Kode pihak ketiga (`lib/`, kerangka perekaman, `firmware/`) tunduk pada lisensi dan keterangan izin di
  `THIRD_PARTY_NOTICES.md`.

## Sitasi

Lihat `CITATION.cff`.
