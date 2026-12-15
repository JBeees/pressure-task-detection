#!/usr/bin/env python3
"""Build the MR60BHA2 v1.6.12 radar application patched to 460800 baud.

Offline only; touches no serial port. Re-implements the single, documented
change of github.com/akkauppi/mr60bha2-internals (docs/BAUD_RATE.md): the
Thumb instruction `mov.w r1, #115200` at application address 0xB196
(file offset 16 + 0xB196 - 0x8000 = 0x31A6) becomes `mov.w r1, #460800`.

Fails unless the source is the exact official image and the result matches
the hash published by that project, so a wrong input can never produce a
flashable file.

    python tools/make_baud460800.py third_party/mr60bha2-internals/vendor/MR60BHA2_eeprom_1.6.12.bin out.bin
"""
import hashlib
import os
import sys

SOURCE_SIZE = 42_356
SOURCE_SHA256 = "10906046140495b54d854b3630a27503c1adb36c614febba8279c854d284ec3d"
TARGET_SHA256 = "023cb6960aa465956bfc58a0902414003579ec7e4c887b35222f0117b78f79ff"
OFFSET = 16 + 0xB196 - 0x8000
ORIGINAL = bytes.fromhex("4f f4 e1 31")      # mov.w r1, #115200
PATCHED = bytes.fromhex("4f f4 e1 21")       # mov.w r1, #460800


def main(src, dst):
    data = open(src, "rb").read()
    if len(data) != SOURCE_SIZE or hashlib.sha256(data).hexdigest() != SOURCE_SHA256:
        sys.exit("source is not the exact official MR60BHA2 v1.6.12 image")
    if data[OFFSET:OFFSET + 4] != ORIGINAL:
        sys.exit("unexpected bytes at 0x%X: %s" % (OFFSET, data[OFFSET:OFFSET + 4].hex()))
    out = data[:OFFSET] + PATCHED + data[OFFSET + 4:]
    diff = [i for i in range(len(data)) if data[i] != out[i]]
    digest = hashlib.sha256(out).hexdigest()
    if digest != TARGET_SHA256:
        sys.exit("result hash %s != published %s" % (digest, TARGET_SHA256))
    if os.path.exists(dst):
        sys.exit("refusing to overwrite %s" % dst)
    with open(dst, "wb") as f:
        f.write(out)
    print("wrote %s (%d bytes), changed byte offsets %s, sha256 %s"
          % (dst, len(out), [hex(i) for i in diff], digest))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
