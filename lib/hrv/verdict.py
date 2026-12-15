"""Usability verdict for each source and for the radar RRI as a whole.

Works only on the JSON report written by ``pipeline.run_session`` (the
``summary.json`` of a session), so sessions analysed before this module
existed can be judged too. User-facing text is Indonesian, like the web UI.

Thresholds (per source, against ECG R peaks over the same span):

    criterion                   layak (good)      terbatas (marginal)
    IBI coverage                >= 90 %           >= 70 %
    IBI MAE                     <= 20 ms          <= 40 ms
    |dSDNN|, |dRMSSD|           <= max(10 %, 3 ms) <= max(25 %, 6 ms)
    |d mean HR| (HR use only)   <= 2 bpm          <= 5 bpm

Anything worse is "belum layak" (fail). The RRI/HRV verdict of a source is
the worst of the first three rows; average heart rate is judged separately,
since a source can be fine for HR while useless for beat-to-beat work.
For reference, the paper reports IBI MAE 5 ms and |dSDNN| 4.1 ms for its
77 GHz radar; mmHRV (Wang et al. 2021) reports MAE 28 ms.
"""
import math

GOOD, MARGINAL, FAIL, NA = "good", "marginal", "fail", "na"
ORDER = {GOOD: 0, MARGINAL: 1, FAIL: 2, NA: 3}
STATUS_LABEL = {GOOD: "Layak", MARGINAL: "Terbatas", FAIL: "Belum layak", NA: "Tidak ada data"}
RADAR = ("wpt", "wpt_hi", "bpf", "sensor")
LABEL = {"wpt": "Radar WPT (pita jantung)", "wpt_hi": "Radar WPT harmonik + AO",
         "bpf": "Radar BPF 0.7–3 Hz", "sensor": "Radar fase jantung modul",
         "verity_ppi": "Verity Sense PPI", "h10_rr": "H10 RR (perangkat)"}

THRESHOLDS = {
    "coverage_pct": (90.0, 70.0),
    "mae_ms": (20.0, 40.0),
    "hrv_rel": (0.10, 0.25),
    "hrv_abs_ms": (3.0, 6.0),
    "hr_bpm": (2.0, 5.0),
}


def _num(v):
    return v is not None and not (isinstance(v, float) and math.isnan(v))


def f(v, d=1):
    """Number formatting; decimal point, like the tables in the web UI."""
    if not _num(v):
        return "—"
    return "%.*f" % (d, v)


def _higher_better(v, good, marginal):
    if not _num(v):
        return NA
    return GOOD if v >= good else MARGINAL if v >= marginal else FAIL


def _lower_better(v, good, marginal):
    if not _num(v):
        return NA
    return GOOD if v <= good else MARGINAL if v <= marginal else FAIL


def _hrv_status(err, ref):
    if not (_num(err) and _num(ref)):
        return NA
    rel_g, rel_m = THRESHOLDS["hrv_rel"]
    abs_g, abs_m = THRESHOLDS["hrv_abs_ms"]
    return _lower_better(err, max(rel_g * ref, abs_g), max(rel_m * ref, abs_m))


def worst(statuses):
    known = [s for s in statuses if s != NA]
    return max(known, key=ORDER.get) if known else NA


def judge_source(res):
    """Criteria and verdicts for one entry of ``report["results"]``."""
    if not res or "error" in res:
        return {"rri": NA, "hr": NA, "criteria": []}
    a = res.get("agreement", {})
    ht, hr, err = res.get("hrv_test", {}), res.get("hrv_ref", {}), res.get("hrv_abs_err", {})
    crit = [
        {"key": "coverage", "name": "Cakupan IBI", "value": res.get("coverage_pct"), "unit": "%",
         "rule": "≥ 90 % layak, ≥ 70 % terbatas",
         "status": _higher_better(res.get("coverage_pct"), *THRESHOLDS["coverage_pct"])},
        {"key": "mae", "name": "MAE IBI", "value": a.get("mae_ms"), "unit": "ms",
         "rule": "≤ 20 ms layak, ≤ 40 ms terbatas",
         "status": _lower_better(a.get("mae_ms"), *THRESHOLDS["mae_ms"])},
        {"key": "sdnn", "name": "|ΔSDNN|", "value": err.get("SDNN"), "unit": "ms",
         "ref": hr.get("SDNN"), "test": ht.get("SDNN"),
         "rule": "≤ 10 % (min 3 ms) layak, ≤ 25 % (min 6 ms) terbatas",
         "status": _hrv_status(err.get("SDNN"), hr.get("SDNN"))},
        {"key": "rmssd", "name": "|ΔRMSSD|", "value": err.get("RMSSD"), "unit": "ms",
         "ref": hr.get("RMSSD"), "test": ht.get("RMSSD"),
         "rule": "≤ 10 % (min 3 ms) layak, ≤ 25 % (min 6 ms) terbatas",
         "status": _hrv_status(err.get("RMSSD"), hr.get("RMSSD"))},
    ]
    hr_crit = {"key": "hr", "name": "|ΔHR rata-rata|", "value": err.get("meanHR"), "unit": "bpm",
               "rule": "≤ 2 bpm layak, ≤ 5 bpm terbatas",
               "status": _lower_better(err.get("meanHR"), *THRESHOLDS["hr_bpm"])}
    # Coverage is a precondition: if most beats are missing, the HRV numbers
    # computed from the remainder are not meaningful, whatever they say.
    return {"rri": worst(c["status"] for c in crit), "hr": hr_crit["status"],
            "criteria": crit + [hr_crit]}


def assess(report):
    """Session verdict from a ``summary.json`` report."""
    results = report.get("results", {})
    sources = {name: judge_source(res) for name, res in results.items()}
    diag = report.get("radar_diag") or {}
    radar_info = report.get("radar") or {}

    # Best radar method: best RRI status, then highest coverage.
    radar = [m for m in RADAR if m in sources and sources[m]["rri"] != NA]
    best = None
    if radar:
        best = min(radar, key=lambda m: (ORDER[sources[m]["rri"]],
                                         -(results[m].get("coverage_pct") or 0.0)))

    findings, recs = [], []

    ref = results.get("h10_rr")
    if ref and "error" not in ref:
        mae = ref.get("agreement", {}).get("mae_ms")
        if _num(mae) and mae <= 2.0:
            findings.append({"level": GOOD, "text": "Referensi ECG valid: RR bawaan H10 hanya "
                             "berselisih %s ms dari R-peak ECG." % f(mae, 1)})
        elif _num(mae):
            findings.append({"level": FAIL, "text": "Referensi meragukan: RR H10 berselisih %s ms dari "
                             "R-peak ECG (seharusnya < 2 ms). Periksa elektroda H10." % f(mae, 1)})
            recs.append("Basahi elektroda H10 dan pastikan strap kencang, lalu ulangi rekaman.")

    if report.get("radar_error"):
        findings.append({"level": FAIL, "text": "Tidak ada data radar: %s." % report["radar_error"]})
        recs.append("Pastikan board radar tersambung dan subjek berada 40–60 cm di bawah radar "
                    "(kartu radar harus menunjukkan ~16 frame fase/detik).")

    ratio = diag.get("heart_peak_ratio")
    if _num(ratio):
        hz, bpm = diag.get("ecg_hr_hz"), diag.get("ecg_hr_bpm")
        if ratio < 2.0:
            findings.append({"level": FAIL, "text": "Spektrum fase radar tidak menunjukkan puncak di frekuensi "
                             "jantung subjek (%s Hz ≈ %s bpm): daya hanya %s× rata-rata pita, setara noise. "
                             "Radar praktis tidak menangkap detak jantung."
                             % (f(hz, 2), f(bpm, 0), f(ratio, 1))})
            recs.append("Arahkan radar tegak lurus ke dada kiri (area jantung), 40–60 cm, tanpa selimut tebal.")
        elif ratio < 4.0:
            findings.append({"level": MARGINAL, "text": "Puncak jantung di spektrum radar lemah (%s× rata-rata "
                             "pita di %s Hz)." % (f(ratio, 1), f(hz, 2))})
        else:
            findings.append({"level": GOOD, "text": "Detak jantung terlihat jelas di spektrum radar (%s× "
                             "rata-rata pita di %s Hz)." % (f(ratio, 1), f(hz, 2))})

    mod_hr, ecg_hr = diag.get("module_hr_bpm"), diag.get("ecg_hr_bpm")
    if _num(mod_hr) and _num(ecg_hr) and abs(mod_hr - ecg_hr) > 5:
        findings.append({"level": FAIL, "text": "Laju jantung hitungan modul radar sendiri (median %s bpm) "
                         "jauh dari ECG (%s bpm): algoritma bawaan modul pun belum mengunci detak."
                         % (f(mod_hr, 0), f(ecg_hr, 0))})
    if _num(ecg_hr) and ecg_hr > 90:
        findings.append({"level": MARGINAL, "text": "HR subjek tinggi (%s bpm), kemungkinan belum dalam kondisi "
                         "istirahat seperti protokol paper." % f(ecg_hr, 0)})
        recs.append("Istirahatkan subjek 5 menit sebelum merekam agar HR turun.")
    br = diag.get("module_br_rpm")
    if _num(br) and br > 20:
        findings.append({"level": MARGINAL, "text": "Napas cepat (median %s/menit). Gerak napas yang besar "
                         "menutupi getaran jantung yang ~10–30× lebih kecil." % f(br, 0)})
        recs.append("Minta subjek bernapas tenang dan perlahan.")
    dist = diag.get("module_distance_cm")
    if _num(dist) and not 30 <= dist <= 80:
        findings.append({"level": MARGINAL, "text": "Jarak target terbaca %s cm, di luar 30–80 cm." % f(dist, 0)})
        recs.append("Atur jarak radar–dada menjadi 40–60 cm.")
    if radar_info.get("clock_restarts"):
        findings.append({"level": MARGINAL, "text": "Board radar sempat restart %d× saat merekam "
                         "(USB terputus); bagian itu tidak dianalisis." % radar_info["clock_restarts"]})
        recs.append("Gunakan kabel USB-C data lain dan colok langsung ke Mac, bukan lewat hub.")

    if best is None:
        overall = {"status": NA, "title": "Tidak ada data radar untuk dinilai",
                   "text": "Sesi ini tidak memiliki data radar yang bisa dibandingkan dengan ECG."}
    else:
        r, st = results[best], sources[best]["rri"]
        a = r.get("agreement", {})
        nums = ("Metode radar terbaik, %s: cakupan %s %%, MAE IBI %s ms, SDNN %s vs ECG %s ms, RMSSD %s vs %s ms"
                % (LABEL[best], f(r.get("coverage_pct"), 0), f(a.get("mae_ms"), 1),
                   f(r["hrv_test"].get("SDNN"), 1), f(r["hrv_ref"].get("SDNN"), 1),
                   f(r["hrv_test"].get("RMSSD"), 1), f(r["hrv_ref"].get("RMSSD"), 1)))
        title = {GOOD: "RRI radar layak digunakan untuk analisis HRV",
                 MARGINAL: "RRI radar terbatas: gunakan dengan hati-hati",
                 FAIL: "RRI radar belum layak digunakan"}[st]
        hr_ok = sources[best]["hr"] in (GOOD, MARGINAL)
        tail = {GOOD: "Interval antar-detak radar cukup dekat dengan ECG untuk SDNN/RMSSD/pNN50.",
                MARGINAL: "Sebagian besar detak tertangkap, tetapi error HRV masih di atas batas ketat; "
                          "laporkan dengan catatan.",
                FAIL: "Jangan gunakan interval atau metrik HRV radar dari sesi ini."
                      + (" HR rata-rata radar masih mendekati ECG." if hr_ok else "")}[st]
        overall = {"status": st, "title": title, "best_method": best,
                   "text": "%s. %s" % (nums, tail)}
        if st != GOOD and not recs:
            recs.append("Lakukan uji 2 menit dan pastikan garis laju jantung radar mengikuti H10 sebelum "
                        "merekam penuh.")

    seen = set()
    recs = [r for r in recs if not (r in seen or seen.add(r))]
    return {"overall": overall, "sources": sources, "findings": findings,
            "recommendations": recs, "status_label": STATUS_LABEL, "thresholds": THRESHOLDS}
