#!/usr/bin/env bash
# Build (+ flash) firmware HRV-radar ke XIAO ESP32-C6 lewat CMake/Ninja langsung.
#
# Sama seperti HB/flash.sh: "pio run" tidak bisa dipakai di mesin ini (paket
# tool-scons PlatformIO rusak), jadi skrip ini memanggil CMake + Ninja + esptool
# langsung memakai toolchain & ESP-IDF yang sudah diunduh PlatformIO. Bedanya,
# skrip ini juga melakukan langkah configure CMake kalau folder build belum ada.
#
# Pakai:  ./flash.sh [port]        build + flash (default: port usbmodem yang terdeteksi)
#         ./flash.sh --build-only  hanya build
set -euo pipefail

BUILD_ONLY=0
if [ "${1:-}" = "--build-only" ]; then
  BUILD_ONLY=1
  shift
fi
# Port default: /dev/cu.usbmodem* pertama yang ada (nomornya berubah sesuai colokan USB).
PORT="${1:-$(ls /dev/cu.usbmodem* 2>/dev/null | head -1)}"
if [ "$BUILD_ONLY" = 0 ] && [ -z "$PORT" ]; then
  echo "XIAO tidak terdeteksi (/dev/cu.usbmodem* tidak ada). Cek kabel USB-C (harus kabel data)."
  exit 1
fi

HERE="$(cd "$(dirname "$0")" && pwd)"
PIO="$HOME/.platformio"
BUILD="$HERE/.pio/build/seeed_xiao_esp32c6"
APP=HRV-radar
ESPTOOL_PY="${ESPTOOL_PY:-}"

export IDF_PATH="$PIO/packages/framework-espidf"
export IDF_PYTHON_ENV_PATH="$PIO/penv/.espidf-5.5.4"
export PATH="$PIO/packages/toolchain-riscv32-esp/bin:$PIO/packages/tool-cmake/bin:$PIO/packages/tool-ninja:$PATH"

if [ ! -f "$BUILD/build.ninja" ]; then
  echo "==> Configure (cmake)"
  cmake -S "$HERE" -B "$BUILD" -G Ninja \
    -DCMAKE_MAKE_PROGRAM="$PIO/packages/tool-ninja/ninja" \
    -DIDF_TARGET=esp32c6 \
    -DPYTHON="$IDF_PYTHON_ENV_PATH/bin/python" \
    -DPYTHON_DEPS_CHECKED=1 \
    -DSDKCONFIG="$HERE/sdkconfig.seeed_xiao_esp32c6" \
    -DSDKCONFIG_DEFAULTS="$HERE/sdkconfig.defaults" \
    -DEXTRA_COMPONENT_DIRS="$HERE/src"
fi

echo "==> Build (ninja)"
cd "$BUILD"
"$PIO/packages/tool-ninja/ninja" $APP.elf partition_table/partition-table.bin
# Sub-build bootloader ikut mencoba membuat bootloader.bin memakai python ESP-IDF
# (yang tidak punya modul esptool) dan gagal di langkah itu. bootloader.elf
# sudah tertaut sebelum langkah tersebut, dan .bin-nya dibuat di bawah.
"$PIO/packages/tool-ninja/ninja" bootloader/bootloader.elf >/dev/null 2>&1 || true
[ -f bootloader/bootloader.elf ] || { echo "bootloader.elf gagal dibuat"; exit 1; }

# esptool: pakai venv sendiri karena env ESP-IDF bawaan PlatformIO tidak punya pip
if [ -z "$ESPTOOL_PY" ]; then
  VENV="$BUILD/../esptool-venv"
  [ -d "$VENV" ] || { python3 -m venv "$VENV"; "$VENV/bin/pip" install -q esptool; }
  ESPTOOL_PY="$VENV/bin/python"
fi
ET="$ESPTOOL_PY -m esptool"

echo "==> ELF -> BIN"
$ET --chip esp32c6 elf2image --flash_mode dio --flash_freq 80m --flash_size 2MB \
    --min-rev-full 0 --max-rev-full 99 \
    -o bootloader/bootloader.bin bootloader/bootloader.elf
$ET --chip esp32c6 elf2image --flash_mode dio --flash_freq 80m --flash_size 2MB \
    --elf-sha256-offset 0xb0 --flash-mmu-page-size 32KB \
    --min-rev-full 0 --max-rev-full 99 \
    -o $APP.bin $APP.elf

if [ "$BUILD_ONLY" = 1 ]; then
  echo "==> Build selesai: $BUILD/$APP.bin"
  exit 0
fi

echo "==> Flash ke $PORT"
$ET --chip esp32c6 --port "$PORT" --baud 460800 \
    --before default_reset --after hard_reset \
    write_flash -z --flash_mode dio --flash_freq 80m --flash_size 2MB \
    0x0 bootloader/bootloader.bin \
    0x8000 partition_table/partition-table.bin \
    0x10000 $APP.bin

echo "==> Selesai. Rekam sesi: cd .. && .venv/bin/python record.py --port $PORT"
