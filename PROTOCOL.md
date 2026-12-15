# Protokol perekaman: radar MR60BHA2 vs Polar H10 (versi 1.0)

## Tujuan
1. **Validasi:** seberapa mirip HR, IBI dan fitur HRV dari radar MR60BHA2 (60 GHz,
   tanpa kontak) dengan ECG Polar H10, saat **duduk** dan **berbaring**, dengan
   napas biasa, tahan napas, dan napas lambat.
2. **Deteksi stres:** apakah perubahan yang terbaca radar cukup untuk membedakan
   istirahat dari tugas mental yang menimbulkan stres.

## Etika
- Mintalah **persetujuan komite etik** institusi sebelum merekam partisipan
  selain peneliti sendiri.
- **Informed consent tertulis** dari setiap partisipan. Jelaskan alat yang
  dipakai (radar daya rendah 60 GHz tanpa kontak, sabuk dada Polar H10), tahan
  napas, tugas hitung yang dirancang membuat tegang, dan hak berhenti kapan saja.
- **ID samaran** (P01–P10) di `participants.csv`. Nama dan kontak disimpan
  terpisah, di luar folder data. Kolom `consent` harus `yes` sebelum
  `run_session.py` mau merekam.
- **Tidak ada keputusan klinis** dari data ini. Kalau ECG H10 menunjukkan
  sesuatu yang tidak biasa, sarankan partisipan memeriksakan diri, jangan
  mendiagnosis.

## Partisipan (target 10)
- Dewasa 18–60 tahun, bisa duduk dan berbaring diam ±10 menit, dan bisa
  menahan napas 20 detik.
- **Kriteria eksklusi:** alat pacu jantung atau implan jantung, aritmia yang
  diketahui, penyakit jantung atau paru, hamil, iritasi kulit di area sabuk dada,
  dan kondisi yang membuat tahan napas atau stres ringan tidak aman.
- Catat (tanpa identitas): kelompok usia, jenis kelamin, kelompok BMI, di `participants.csv`.
- Sebelum sesi: tanpa kafein ≥2 jam, tanpa olahraga berat ≥2 jam, kandung kemih kosong.

## Ruangan dan alat
- Satu orang saja di depan radar (berkas radar ±60°). Tanpa kipas, tirai
  bergerak, atau benda logam bergerak di dekatnya.
- Radar di tripod, **50 cm dari dada**, menghadap lurus ke dada (spesifikasi
  modul: 0,4–1,5 m). Ukur dengan meteran, jangan memakai angka jarak dari modul.
  - **Duduk:** kursi bersandar, radar setinggi tulang dada.
  - **Berbaring:** telentang di matras, radar di atas dada (di lengan tripod),
    menghadap ke bawah.
- Polar H10: elektroda dibasahi, sabuk di bawah dada. Catat ID-nya (tercetak di
  sensor) dan pakai `--h10 <ID>`, supaya tidak tersambung ke H10 orang lain.
- Laptop terhubung ke daya AC dan volume speaker cukup. Cek aba-aba dengan
  `python run_session.py --test-voice` (suara Indonesia: Damayanti di macOS,
  espeak-ng di Linux, "Microsoft Andika" di Windows).
  Ponsel partisipan dalam mode senyap.

## Urutan sesi per partisipan (~45 menit)

| # | Kondisi | Posisi | Isi | Durasi rekam* |
|---|---|---|---|---|
| 0 | persiapan | – | consent, pasang H10, `python firmware/check_radar.py --collection` | ~5 menit |
| 1 | `C1_duduk_diam` | duduk | diam, napas biasa, 300 s | ~6,5 menit |
| 2 | `C2_duduk_tahan_napas` | duduk | 30 s napas biasa, lalu 3 × (tahan 20 s + napas 40 s) | ~5 menit |
| – | jeda | – | pindah ke matras, ±2 menit | |
| 3 | `C3_berbaring_diam` | berbaring | diam, napas biasa, 300 s | ~6,5 menit |
| 4 | `C4_berbaring_napas` | berbaring | napas lambat berirama 6/menit (aba-aba "tarik"/"buang"), 240 s | ~5,5 menit |
| – | jeda | – | kembali ke kursi, ±2 menit | |
| 5 | `C5_stres` | duduk | baseline 180 s, tugas hitung 180 s, pemulihan 180 s | ~10,5 menit |

\*Termasuk warm-up 60 s (H10 stabil, radar mode normal) dan ±18 s di awal dan akhir.

**C5 selalu terakhir**, supaya efek tugas stres tidak terbawa ke kondisi lain.
Kondisi C1–C4 sengaja tidak diacak, karena perpindahan posisi juga butuh waktu.
Catat kalau urutan terpaksa diubah.

### Tugas stres (C5, blok `tugas`)
Format PASAT dalam hati: angka 1–9 diucapkan satu per satu, dan partisipan
menjumlahkan **dua angka terakhir di dalam hati**, tanpa bersuara dan tanpa
bergerak. Jaraknya 3,0 detik, lalu 2,4 detik, lalu 2,0 detik (makin cepat).
Partisipan **tidak** perlu menjawab, karena berbicara dan bergerak merusak
sinyal radar. Skor stres subjektif (0–10) ditanyakan operator sebelum sesi
dan sesudah tugas. `run_session.py` meminta keduanya.

## Langkah operator per kondisi
1. Atur posisi sesuai kolom "Posisi", lalu cek jarak 50 cm dengan meteran.
2. Jalankan
   `python run_session.py --participant P01 --condition C1_duduk_diam --h10 <ID>`
   (`python` = `.venv/bin/python` di macOS/Linux, `.venv\Scripts\python` di
   Windows; di Windows tambahkan `--port COMx` kalau port tidak terdeteksi).
3. Bacakan instruksi singkat: *"Selama rekaman, tetap diam, jangan bicara,
   ikuti aba-aba suara."*
4. Tekan Enter. Tunggu sampai log menampilkan `warm-up done`,
   `radar version … OK` dan `block_start`.
5. Amati dari jauh. Kalau partisipan batuk, bergerak atau berbicara, catat
   detiknya di `--notes` sesi berikutnya atau di lembar catatan.
6. Setelah selesai, jalankan
   `python analyze_session.py "<folder sesi>"`. Lanjut hanya kalau
   collection ~14 pasang/detik dan HR radar tidak jauh dari HR ECG. Kalau tidak,
   ulangi kondisi itu.

## Keselamatan
- Tahan napas: partisipan boleh bernapas kapan saja kalau tidak nyaman. Cukup
  dicatat, tidak perlu mengulang.
- Tugas stres: jelaskan bahwa tugasnya memang dibuat sulit dan tidak dinilai.
  Lakukan *debrief* sesudahnya.
- Hentikan sesi kalau partisipan pusing, sesak, atau minta berhenti.

## Data
`data/<ID>/<ID>_<kondisi>_<waktu>/` berisi:
- `radar_raw.csv`: tile collection (hex), frame lain, dan perintah TX;
- `radar_phase.csv`, `radar_vitals.csv`: mode normal;
- `h10_ecg.csv`, `h10_rr.csv`;
- `events.csv`: blok dan aba-aba, di jam yang sama;
- `meta.json`, `session_info.json`;
- `analysis/`: hasil `analyze_session.py`.

Cadangkan folder `data/` setelah setiap partisipan.
