# Third-Party Notices

Repositori ini memuat atau bergantung pada karya pihak lain. Bagian di bawah mencatat asal, lisensi, dan
perubahan yang dilakukan.

## 1. mr60bha2-internals (akkauppi)

- **Sumber:** https://github.com/akkauppi/mr60bha2-internals
- **Commit yang dipakai:** `b4c42a8`
- **Lisensi:** MIT
- **Dipakai di:** `firmware/esp32/` (firmware jembatan XIAO ESP32-C6) dan alat patch baud radar
  (115200 → 460800) di `firmware/radar/`
- **Perubahan oleh penulis skripsi:** `MMWAVE_BAUD diubah ke 460800; penambahan keluaran RW/CMD;`

```
MIT License

Copyright (c) 2026 Antti and contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

Lisensi MIT hanya mencakup kode tulisan akkauppi, bukan firmware Seeed (lihat bagian 2).

## 2. Firmware Seeed MR60BHA2 (tidak disertakan)

- Image firmware resmi (`MR60BHA2_eeprom_1.6.12.bin`) dan image hasil patch **tidak disertakan** di
  repositori ini karena merupakan karya Seeed Studio dan turunannya.
- Cara memperoleh: unduh image resmi dari Seeed, lalu bangun patch dengan alat pada bagian 1.
- Berkas `*.bin` dan folder `vendor/` masuk `.gitignore`.

## 3. Kode lab / dosen pembimbing

- **Berkas:** `lib/` (`hrv/`, `sigcorr/`, `studylib.py`, `platform_io.py`), `run_session.py`,
  `analyze_session.py`, `protocols.py`, `[ISI: berkas lain yang berasal dari dosen]`
- **Pemilik:** `Eko Sakti Pramukantoro, S.Kom., M.Kom., Ph.D.`
- **Dasar penyertaan:** izin dosen pembimbing untuk mengunggah kode ini ke repositori publik, `diberikan melalui email pada 12 Desember 2026.`
- **Lisensi:** `dibagikan dengan izin pemilik`
- Metode pengolahan radar pada `lib/` dibekukan per 14 Oktober 2026 dan tidak disetel ulang untuk
  penelitian ini.
- Perubahan oleh penulis skripsi: `hr_band` bawah pada `radar_beats` di `lib/studylib.py` diubah dari
  0,8 Hz menjadi 1,0 Hz.

## 4. Dataset WESAD (tidak didistribusikan ulang)

Data WESAD tidak ada di repositori ini; unduh sendiri dari sumber resminya. Sitasi:

> Schmidt, P., Reiss, A., Duerichen, R., Marberger, C., dan Van Laerhoven, K. (2018).
> Introducing WESAD, a Multimodal Dataset for Wearable Stress and Affect Detection.
> *Proceedings of the 20th ACM International Conference on Multimodal Interaction (ICMI)*.

Periksa syarat penggunaan dataset pada halaman unduhannya sebelum memakai atau mempublikasikan hasil turunan.

## 5. Pustaka Python

Dependensi (mis. NumPy, SciPy, pandas, scikit-learn, XGBoost, NeuroKit2, SHAP, matplotlib, joblib, pyserial,
bleak) dipasang dari PyPI dan **tidak disalin** ke repositori ini. Tiap pustaka tunduk pada lisensinya
sendiri. Versi tepat tercatat di `uv.lock`.

## 6. Bahan bacaan aplikasi kuis

- **Berkas:** `Aplikasi Hitung/Keanekaragaman-Hayati.pdf`
- **Karya:** Yuliani, E.L., Heri, V., Bakara, D.O., Sammy, J., dan Ariesta, D.L. (2023). *Keanekaragaman Hayati – Pengenalan
  Materi untuk Pengembangan Kurikulum Merdeka dan Muatan Lokal Sekolah Dasar dan Sekolah Menengah Pertama di Kabupaten
  Kapuas Hulu*. Bogor: CIFOR dan Yayasan Riak Bumi.
- **DOI:** https://doi.org/10.17528/cifor/008808
- **Sumber:** https://www.landscapealliance.org/id/pengetahuan/publikasi/8808/
- **Lisensi:** Creative Commons Attribution 4.0 International (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/
- **Perubahan:** tidak ada. Berkas disertakan apa adanya sebagai bahan bacaan pada sesi baca.
- Lisensi MIT pada `LICENSE` tidak berlaku untuk berkas ini.
