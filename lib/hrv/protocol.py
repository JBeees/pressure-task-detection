"""Byte/line level parsers for every data source.

* MR60BHA2 radar: lines printed by ``firmware/`` (``PH,<t_us>,...``) and, as a
  fallback, the ESP_LOG lines printed by the HB/sleepQuality/vo2max firmware.
* Polar Measurement Data (PMD) service: ECG (H10) and PPI (Verity Sense) frames,
  per Polar's "online measurement" document (polar-ble-sdk, Aug 2024).
* Bluetooth Heart Rate Measurement characteristic (0x2A37): H10 RR intervals.
"""
import re
import struct

# ---------------------------------------------------------------------------
# MR60BHA2 radar (serial lines)
# ---------------------------------------------------------------------------

# Legacy HB firmware: "I (12345) MR60BHA2: Phase        : total=.. breath=.. heart=.."
_LEGACY_PHASE_RE = re.compile(
    r"\((\d+)\).*?Phase\s*:\s*total=(-?[\d.eE+-]+)\s+breath=(-?[\d.eE+-]+)\s+heart=(-?[\d.eE+-]+)")
_LEGACY_HR_RE = re.compile(r"\((\d+)\).*?Heart rate\s*:\s*([\d.]+)")
_LEGACY_BR_RE = re.compile(r"\((\d+)\).*?Breath rate\s*:\s*([\d.]+)")
_LEGACY_DIST_RE = re.compile(r"\((\d+)\).*?Distance\s*:\s*([\d.]+)\s*cm\s*\(target=(\d+)\)")


def parse_radar_line(line):
    """Parse one serial line from the radar board.

    Returns ``(kind, dev_us, id, values)`` or ``None`` for lines that carry no
    data. ``kind`` is one of ``"PH"`` (values = total, breath, heart), ``"HR"``,
    ``"BR"`` (values = rate), ``"DI"`` (values = flag, cm) or ``"ST"``
    (values = frames_ok, checksum_errors). ``id`` is ``None`` for legacy lines,
    whose ``dev_us`` only has the 1 ms resolution of the ESP_LOG tick.
    """
    line = line.strip()
    if not line:
        return None
    if len(line) > 3 and line[2] == "," and line[:2] in ("PH", "HR", "BR", "DI", "ST"):
        parts = line.split(",")
        kind = parts[0]
        try:
            dev_us = int(parts[1])
            if kind == "ST":
                return kind, dev_us, None, (int(parts[2]), int(parts[3]))
            frame_id = int(parts[2])
            values = tuple(float(p) for p in parts[3:])
        except (ValueError, IndexError):
            return None
        expected = {"PH": 3, "HR": 1, "BR": 1, "DI": 2}[kind]
        if len(values) != expected:
            return None
        return kind, dev_us, frame_id, values

    m = _LEGACY_PHASE_RE.search(line)
    if m:
        return "PH", int(m.group(1)) * 1000, None, tuple(float(g) for g in m.groups()[1:])
    m = _LEGACY_HR_RE.search(line)
    if m:
        return "HR", int(m.group(1)) * 1000, None, (float(m.group(2)),)
    m = _LEGACY_BR_RE.search(line)
    if m:
        return "BR", int(m.group(1)) * 1000, None, (float(m.group(2)),)
    m = _LEGACY_DIST_RE.search(line)
    if m:
        return "DI", int(m.group(1)) * 1000, None, (float(m.group(3)), float(m.group(2)))
    return None


# ---------------------------------------------------------------------------
# Polar PMD service
# ---------------------------------------------------------------------------

PMD_SERVICE = "fb005c80-02e7-f387-1cad-8acd2d8df0c8"
PMD_CONTROL = "fb005c81-02e7-f387-1cad-8acd2d8df0c8"
PMD_DATA = "fb005c82-02e7-f387-1cad-8acd2d8df0c8"
HR_MEASUREMENT = "00002a37-0000-1000-8000-00805f9b34fb"

PMD_ECG = 0x00
PMD_PPI = 0x03

H10_ECG_FS = 130.0

# Control point: op 0x02 = start, then measurement type, then settings encoded
# as (setting type, count=1, uint16 LE value).
#   ECG: sample rate (type 0) = 130 Hz, resolution (type 1) = 14 bit.
#   PPI: no settings.
START_ECG = bytes([0x02, PMD_ECG, 0x00, 0x01, 0x82, 0x00, 0x01, 0x01, 0x0E, 0x00])
START_PPI = bytes([0x02, PMD_PPI])
STOP_ECG = bytes([0x03, PMD_ECG])
STOP_PPI = bytes([0x03, PMD_PPI])

# PMD epoch is 2000-01-01T00:00:00Z, nanoseconds.


def parse_pmd_frame(data):
    """Split a PMD data notification into ``(meas_type, ts_ns, frame_type,
    compressed, payload)``. ``ts_ns`` is the device timestamp of the last
    sample in the frame."""
    data = bytes(data)
    if len(data) < 10:
        raise ValueError("PMD frame too short: %d bytes" % len(data))
    meas_type = data[0] & 0x3F
    ts_ns = struct.unpack_from("<Q", data, 1)[0]
    frame_type = data[9] & 0x7F
    compressed = bool(data[9] & 0x80)
    return meas_type, ts_ns, frame_type, compressed, data[10:]


def parse_ecg_samples(payload):
    """ECG frame type 0: consecutive 24-bit signed little-endian samples, µV."""
    payload = bytes(payload)
    out = []
    for i in range(0, len(payload) - 2, 3):
        out.append(int.from_bytes(payload[i:i + 3], "little", signed=True))
    return out


def parse_ppi_samples(payload):
    """PPI frame type 0: 6-byte samples ``(hr bpm, ppi ms, error ms, flags)``.

    flags bit0 = 1 -> PP measurement not valid; bit1 = 0 -> poor/no skin
    contact; bit2 = 1 -> skin contact not supported.
    """
    payload = bytes(payload)
    out = []
    for i in range(0, len(payload) - 5, 6):
        hr, ppi, err, flags = struct.unpack_from("<BHHB", payload, i)
        out.append((hr, ppi, err, flags))
    return out


def parse_control_response(data):
    """PMD control point indication ``F0 <op> <type> <status> ...``.

    Returns ``(op, meas_type, status)``; status 0 means success."""
    data = bytes(data)
    if len(data) < 4 or data[0] != 0xF0:
        return None
    return data[1], data[2], data[3]


# ---------------------------------------------------------------------------
# Bluetooth Heart Rate Measurement (0x2A37)
# ---------------------------------------------------------------------------

def parse_hr_measurement(data):
    """Return ``(hr_bpm, [rr_ms, ...])``. RR values come in 1/1024 s units."""
    data = bytes(data)
    flags = data[0]
    i = 1
    if flags & 0x01:
        hr = struct.unpack_from("<H", data, i)[0]
        i += 2
    else:
        hr = data[i]
        i += 1
    if flags & 0x08:            # energy expended present
        i += 2
    rr = []
    if flags & 0x10:
        while i + 1 < len(data):
            rr.append(struct.unpack_from("<H", data, i)[0] * 1000.0 / 1024.0)
            i += 2
    return hr, rr
