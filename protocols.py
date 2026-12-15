"""Recording protocols of the radar-h10-study (version 1.0).

Each condition is a list of blocks run while the radar is in collection mode.
build_schedule() turns a condition into timed events
(t_seconds_from_block_0, kind, value, speech) that run_session.py executes;
"speech" is spoken by macOS `say` (Indonesian voice Damayanti if installed).

Conditions (per participant, in this order; see PROTOCOL.md):
  C1_duduk_diam            seated, still, normal breathing          300 s
  C2_duduk_tahan_napas     seated, 3 x 20 s breath-hold             210 s
  C3_berbaring_diam        supine, still, normal breathing          300 s
  C4_berbaring_napas       supine, paced breathing 6/min            240 s
  C5_stres                 seated: baseline / mental task / recovery 540 s
"""
import random

PROTOCOL_VERSION = "1.0"


def _blocks_c2():
    b = [dict(name="napas_normal_0", seconds=30, say="Duduk diam dan bernapas biasa.")]
    for k in range(1, 4):
        b.append(dict(name="tahan_%d" % k, seconds=20, say="Tahan napas."))
        b.append(dict(name="napas_normal_%d" % k, seconds=40, say="Bernapas biasa."))
    return b


CONDITIONS = {
    "C1_duduk_diam": dict(
        posture="duduk",
        setup="Duduk tegak bersandar, radar setinggi dada, 50 cm di depan dada, menghadap lurus.",
        blocks=[dict(name="diam", seconds=300,
                     say="Duduk diam, bernapas biasa, jangan bicara.")]),
    "C2_duduk_tahan_napas": dict(
        posture="duduk",
        setup="Sama seperti C1.",
        blocks=_blocks_c2()),
    "C3_berbaring_diam": dict(
        posture="berbaring",
        setup="Berbaring telentang, radar di atas dada (50 cm), menghadap lurus ke dada.",
        blocks=[dict(name="diam", seconds=300,
                     say="Berbaring diam, bernapas biasa, jangan bicara.")]),
    "C4_berbaring_napas": dict(
        posture="berbaring",
        setup="Sama seperti C3.",
        blocks=[dict(name="napas_6pm", seconds=240, pace_bpm=6,
                     say="Ikuti aba-aba. Tarik napas dan buang napas perlahan.")]),
    "S2_baseline": dict(
        posture="duduk",
        setup="Duduk tegak di depan layar, radar setinggi dada, 50 cm di depan dada. Tangan hanya memegang mouse.",
        blocks=[
            dict(name="r", seconds=120, say="Duduk diam, bernapas biasa, jangan bicara."),
            dict(name="baca", seconds=1200, say="Baca bahan bacaan di layar dengan tenang, tanpa bersuara."),
            dict(name="jeda", seconds=60, say="Istirahat sebentar. Duduk diam, jangan berpindah posisi."),
        ]),
    "C5_stres": dict(
        posture="duduk",
        setup="Sama seperti C1. Peneliti menanyakan skor stres sebelum dan sesudah.",
        blocks=[
            dict(name="baseline", seconds=180, say="Istirahat. Duduk diam dan bernapas biasa."),
            dict(name="tugas", seconds=180, pasat=True,
                 say=("Tugas hitung. Anda akan mendengar angka satu per satu. "
                      "Jumlahkan dua angka terakhir di dalam hati, tanpa bersuara dan tanpa bergerak. "
                      "Angka akan datang semakin cepat. Mulai.")),
            dict(name="pemulihan", seconds=180, say="Tugas selesai. Istirahat, duduk diam, bernapas biasa."),
        ]),
}


def build_schedule(condition, seed=None):
    """[(t, kind, value, speech)] sorted by t; t = 0 is the start of block 0.
    kinds: block_start, block_end, cue. Total length = sum of block seconds."""
    spec = CONDITIONS[condition]
    rng = random.Random(seed)
    ev, t = [], 0.0
    for blk in spec["blocks"]:
        name, dur = blk["name"], float(blk["seconds"])
        ev.append((t, "block_start", name, blk.get("say")))
        if blk.get("pace_bpm"):
            half = 30.0 / blk["pace_bpm"]
            k, tt = 0, t + 8.0                       # let the instruction finish
            while tt < t + dur - 1.0:
                ev.append((tt, "cue", "in" if k % 2 == 0 else "out",
                           "tarik" if k % 2 == 0 else "buang"))
                k += 1
                tt += half
        if blk.get("pasat"):
            # PASAT-style silent addition: a digit every 3.0 s, then 2.4 s,
            # then 2.0 s (each third of the block), after a 14 s instruction.
            tt, third = t + 14.0, dur / 3.0
            while tt < t + dur - 1.0:
                rel = tt - t
                step = 3.0 if rel < third else 2.4 if rel < 2 * third else 2.0
                d = rng.randint(1, 9)
                ev.append((tt, "cue", "digit_%d" % d, str(d)))
                tt += step
        t += dur
        ev.append((t, "block_end", name, None))
    return sorted(ev, key=lambda e: (e[0], e[1] != "block_end"))


def total_seconds(condition):
    return float(sum(b["seconds"] for b in CONDITIONS[condition]["blocks"]))
