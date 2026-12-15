"""Cross-platform helpers (macOS, Linux, Windows): serial port discovery and
spoken cues.

Serial: the XIAO ESP32-C6 enumerates as a USB CDC device with Espressif's
vendor id 0x303A (/dev/cu.usbmodem* on macOS, /dev/ttyACM* on Linux, COMx on
Windows); pyserial's list_ports finds it on all three.

Speech (Indonesian if a voice is installed, else the system default):
  macOS    `say -v Damayanti`
  Linux    `espeak-ng -v id` (or `espeak`), else `spd-say -l id`
  Windows  PowerShell + System.Speech (SAPI); picks an id-ID voice such as
           "Microsoft Andika" when the Indonesian speech pack is installed
Every call is non-blocking (a short-lived subprocess). If no engine exists the
text is printed instead, so a session never fails because of audio.
"""
import glob
import shutil
import subprocess
import sys

ESPRESSIF_VID = 0x303A


# ---------------------------------------------------------------------------
# Serial
# ---------------------------------------------------------------------------

def find_xiao_ports():
    """Candidate XIAO ports, Espressif USB devices first."""
    ports = []
    try:
        from serial.tools import list_ports
        found = list(list_ports.comports())
        ports = [p.device for p in found if p.vid == ESPRESSIF_VID]
        ports += [p.device for p in found if p.vid != ESPRESSIF_VID and p.device not in ports
                  and ("usbmodem" in p.device or "ttyACM" in p.device)]
    except Exception:       # noqa: BLE001 - fall back to globbing
        pass
    if not ports and sys.platform != "win32":
        ports = sorted(glob.glob("/dev/cu.usbmodem*")) + sorted(glob.glob("/dev/ttyACM*"))
    return ports


# ---------------------------------------------------------------------------
# Speech
# ---------------------------------------------------------------------------

_ENGINE = None


def _windows_ps(text):
    t = text.replace("'", "''")
    return ("Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "$v = $s.GetInstalledVoices() | Where-Object { $_.VoiceInfo.Culture.Name -eq 'id-ID' } "
            "| Select-Object -First 1; "
            "if ($v) { $s.SelectVoice($v.VoiceInfo.Name) }; "
            "$s.Speak('%s')" % t)


def speech_engine():
    """(name, builder) where builder(text) -> argv. Cached."""
    global _ENGINE
    if _ENGINE is not None:
        return _ENGINE
    plat = sys.platform
    if plat == "darwin" and shutil.which("say"):
        voices = ""
        try:
            voices = subprocess.run(["say", "-v", "?"], capture_output=True, text=True, timeout=5).stdout
        except Exception:   # noqa: BLE001
            pass
        v = ["-v", "Damayanti"] if "Damayanti" in voices else []
        _ENGINE = ("say" + (" (Damayanti)" if v else ""), lambda t: ["say"] + v + [t])
    elif plat.startswith("linux") and (shutil.which("espeak-ng") or shutil.which("espeak")):
        exe = shutil.which("espeak-ng") or shutil.which("espeak")
        _ENGINE = ("espeak (id)", lambda t: [exe, "-v", "id", "-s", "150", t])
    elif plat.startswith("linux") and shutil.which("spd-say"):
        _ENGINE = ("spd-say (id)", lambda t: ["spd-say", "-l", "id", t])
    elif plat == "win32" and (shutil.which("powershell") or shutil.which("pwsh")):
        exe = shutil.which("powershell") or shutil.which("pwsh")
        _ENGINE = ("PowerShell SAPI", lambda t: [exe, "-NoProfile", "-NonInteractive", "-Command", _windows_ps(t)])
    else:
        _ENGINE = ("none (printed)", None)
    return _ENGINE


def speak(text):
    """Speak without blocking; print if no engine is available."""
    name, build = speech_engine()
    if build is None:
        print("[cue]", text, flush=True)
        return
    try:
        flags = {}
        if sys.platform == "win32":
            flags["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        subprocess.Popen(build(text), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **flags)
    except OSError:
        print("[cue]", text, flush=True)


def expand_paths(args):
    """Expand glob patterns ourselves (Windows shells pass them literally)."""
    out = []
    for a in args:
        hits = sorted(glob.glob(a)) if any(ch in a for ch in "*?[") else [a]
        out.extend(hits)
    return out
