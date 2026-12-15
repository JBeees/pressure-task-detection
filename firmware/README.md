# Firmware: ESP32 (XIAO) + patch aplikasi radar MR60BHA2

Kit Seeed MR60BHA2 berisi **dua prosesor dengan flash terpisah**:

| Prosesor | Firmware | Folder |
|---|---|---|
| XIAO ESP32-C6 | firmware studi (sumber ada di sini) | `esp32/` |
| Modul radar (ADT6101P, Cortex-M3) | aplikasi Seeed v1.6.12 + patch baud 460800 (1 byte) | `radar/` |

Mem-flash XIAO **tidak** mengubah radar, dan sebaliknya.

## A. Firmware ESP32 (`esp32/`)

Fungsinya:
- Membaca UART radar di **460800 baud** (`MMWAVE_BAUD` di `src/main.c`; ganti ke
  115200 kalau radar masih memakai aplikasi asli).
- Mencetak satu baris CSV per frame dengan cap waktu µs: `PH`, `HR`, `BR`, `DI`,
  `ST`, plus `RW,<t_us>,<id>,<tipe>,<len>,<hex>` untuk tipe lain, termasuk tile
  collection `0A32`/`0A34`.
- Meneruskan **hanya tiga perintah** dari PC ke radar: `CMD,VER`, `CMD,ON`
  (mode collection) dan `CMD,OFF`. Perintah lain, termasuk `0x3000` (masuk
  bootloader), tidak bisa terkirim. Setiap perintah yang terkirim dikonfirmasi
  dengan baris `TX,<t_us>,<nama>`.

**Cara 1: image siap-flash (macOS, Linux, Windows; disarankan).**
`esp32/prebuilt/radar-h10-study-esp32c6-460800.bin` berisi bootloader, tabel
partisi dan aplikasi dalam satu file, untuk offset `0x0`. SHA-256-nya ada di
`esp32/prebuilt/SHA256SUMS`. File ini sudah diuji: di-flash dengan perintah di
bawah, lalu `check_radar.py --collection` = OK. `esptool` sudah termasuk di
`requirements.txt`.

| OS | Perintah (dari folder studi) |
|---|---|
| macOS | `.venv/bin/python -m esptool --chip esp32c6 --port /dev/cu.usbmodem101 --baud 460800 write_flash 0x0 firmware/esp32/prebuilt/radar-h10-study-esp32c6-460800.bin` |
| Linux | `.venv/bin/python -m esptool --chip esp32c6 --port /dev/ttyACM0 --baud 460800 write_flash 0x0 firmware/esp32/prebuilt/radar-h10-study-esp32c6-460800.bin` |
| Windows | `.venv\Scripts\python -m esptool --chip esp32c6 --port COM5 --baud 460800 write_flash 0x0 firmware\esp32\prebuilt\radar-h10-study-esp32c6-460800.bin` |

Nama port: lihat `python -m serial.tools.list_ports -v`; XIAO memakai vendor ID
`303A` (Espressif). Kalau flashing gagal tersambung, tahan tombol **BOOT** di
XIAO, tekan **RESET**, lepas BOOT, lalu ulangi.

**Cara 2: build dari sumber (macOS/Linux).** Memakai ESP-IDF 5.5.4 bawaan
PlatformIO (lihat `flash.sh`, skrip bash):
```bash
cd firmware/esp32
./flash.sh /dev/ttyACM0               # build + flash   (macOS: /dev/cu.usbmodem…)
./flash.sh --build-only
```
Di Windows, build dari sumber paling mudah lewat WSL2 atau dengan ESP-IDF
for Windows (`idf.py build`). Untuk perekaman, cara 1 sudah cukup.

## B. Patch aplikasi radar ke 460800 baud (sekali per kit)

**Kenapa:** mode collection (data range–Doppler kompleks kanal A/C) hanya
~4,9 frame/detik di 115200 baud. Di laju itu gerak napas membuat fase tidak
bisa di-unwrap (uji C03). Dengan 460800 baud lajunya **14,2 frame/detik**, dan
sinyal jantung terlihat saat napas biasa (uji CH01–CH03).

**Sumber:** patch satu instruksi dari
[akkauppi/mr60bha2-internals](https://github.com/akkauppi/mr60bha2-internals)
(commit `b4c42a8`), `docs/BAUD_RATE.md` dan `docs/FIRMWARE_UPDATE.md`.

> ⚠️ Ini menulis flash radar. Kalau transfer terputus, pemulihan lewat
> bootloader UART sudah terbukti. Kalau bootloader-nya sendiri rusak, hanya
> J-Link (SWD) yang bisa memulihkan. Pakai daya stabil dan jangan cabut USB.

| | Nilai |
|---|---|
| Image resmi | `MR60BHA2_eeprom_1.6.12.bin`, 42.356 byte, SHA-256 `10906046140495b54d854b3630a27503c1adb36c614febba8279c854d284ec3d` |
| Image patch 460800 | 1 byte berubah (offset `0x31A9`, `mov.w r1,#115200` → `#460800`), SHA-256 `023cb6960aa465956bfc58a0902414003579ec7e4c887b35222f0117b78f79ff` |
| Versi yang dilaporkan radar | tetap `04 01 06 0C` |

**Sistem operasi:** tool updater akkauppi memakai modul `termios` dan hanya
jalan di **Linux atau macOS**. Di Windows, lakukan patch ini sekali per kit di
komputer Linux/macOS, atau lewat **WSL2** dengan `usbipd-win` untuk meneruskan
port USB XIAO ke WSL. Setelah radar di-patch, perekaman dan analisis bisa
dilakukan di Windows.

Langkah (Linux atau macOS, dari folder studi; ganti `/dev/ttyACM0` dengan
`/dev/cu.usbmodem…` di macOS):
```bash
# 0. alat: arduino-cli + core esp32 3.3.3, dan venv studi (sudah berisi xmodem 0.4.5)
brew install arduino-cli     # macOS; Linux: lihat arduino.github.io/arduino-cli (install.sh)
arduino-cli core install esp32:esp32@3.3.3 \
  --additional-urls https://espressif.github.io/arduino-esp32/package_esp32_index.json
git clone https://github.com/akkauppi/mr60bha2-internals firmware/radar/mr60bha2-internals
git -C firmware/radar/mr60bha2-internals checkout b4c42a8
R=firmware/radar/mr60bha2-internals

# 1. image resmi + verifikasi
mkdir -p $R/vendor/experimental
curl -L -o $R/vendor/MR60BHA2_eeprom_1.6.12.bin \
  https://files.seeedstudio.com/wiki/mmwave-for-xiao/mr60/firmware/MR60BHA2_eeprom_1.6.12.bin
sha256sum $R/vendor/MR60BHA2_eeprom_1.6.12.bin           # harus 10906046…ec3d (macOS: shasum -a 256)

# 2. image patch + manifest (builder akkauppi); cek silang dengan skrip kita
.venv/bin/python $R/tools/build_baud_firmware.py $R/vendor/MR60BHA2_eeprom_1.6.12.bin \
  --baud 460800 --output $R/vendor/experimental/baud460800.bin
.venv/bin/python firmware/radar/make_baud460800.py $R/vendor/MR60BHA2_eeprom_1.6.12.bin /tmp/check.bin
sha256sum $R/vendor/experimental/baud460800.bin /tmp/check.bin       # keduanya 023cb696…

# 3. bridge OTA ke XIAO (sementara)
arduino-cli compile --fqbn 'esp32:esp32:XIAO_ESP32C6:CDCOnBoot=cdc,EraseFlash=none' \
  --build-path build/ota-passthrough $R/firmware/ota_passthrough
arduino-cli upload -p /dev/ttyACM0 \
  --fqbn 'esp32:esp32:XIAO_ESP32C6:CDCOnBoot=cdc,EraseFlash=none' --input-dir build/ota-passthrough

# 4. transfer (cek versi -> 0x3000 -> XMODEM 331 blok)
.venv/bin/python $R/tools/update_radar_experimental.py --port /dev/ttyACM0 \
  --firmware $R/vendor/experimental/baud460800.bin \
  --manifest $R/vendor/experimental/baud460800.bin.json \
  --running-application-baud 115200 \
  --output-dir firmware/radar/update-$(date +%Y%m%d-%H%M%S) --session radar-update

# 5. firmware studi kembali ke XIAO, lalu cek
.venv/bin/python -m esptool --chip esp32c6 --port /dev/ttyACM0 --baud 460800 \
  write_flash 0x0 firmware/esp32/prebuilt/radar-h10-study-esp32c6-460800.bin
.venv/bin/python firmware/check_radar.py --collection        # harus "OK", ~14 pasang/detik
```

**Kembali ke aplikasi resmi (115200):** kompilasi
`$R/firmware/baud_transition_passthrough` dengan
`compiler.cpp.extra_flags=-DMR60_APPLICATION_BAUD=460800UL`, upload ke XIAO,
lalu jalankan `$R/tools/update_radar_official.py --firmware
$R/vendor/MR60BHA2_eeprom_1.6.12.bin --force-reinstall-target …`, dan ubah
`MMWAVE_BAUD` kembali ke 115200.

**Kit yang dipakai pilot** sudah di-patch pada 14 Okt 2026: 331/331 blok,
0 error. Transkripnya ada di `../signal-correlation/radar_updates/`.

## C. Sebelum setiap sesi

```bash
.venv/bin/python firmware/check_radar.py --collection        # macOS/Linux
.venv\Scripts\python firmware\check_radar.py --collection    # Windows
```
Harus mencetak `OK`: link UART hidup, versi `0401060C`, ~14 pasang/detik,
dan mode normal kembali setelah OFF.
