"""Reviewer item C3: does the false-alarm ranking survive a pipeline that could
run live? Causal filters + running normaliser (dreamchannel/realtime.py).

Same protocol as the offline benchmark, redone end to end in real-time mode:
- HMC, same 8 training / 8 test nights. Both CNNs are retrained on causally
  filtered, running-normalised training REM; rule detectors use causal
  velocity and causally filtered templates.
- Thresholds: 90% / 70% synthetic sensitivity on base-shape injections into
  test-night REM (same as offline, same known leakage: the test nights are
  also the calibration nights; Sleep-EDF is the clean replication).
- False alarms per hour of REM on HMC test nights and on all 20 Sleep-EDF
  nights, with Poisson and night-level bootstrap CIs. Warm-up REM (before
  2 min of REM history) is excluded from both events and hours.
- Detection delay on the injections: time from the end of the synthetic
  signal to the first above-threshold score, counting each detector's
  window lookahead and the 0.2 s resampling latency.

Nothing here touches TWC_USA or the frozen offline thresholds.
Writes results/realtime_benchmark.json.
Usage: python -E -P scripts/run_realtime_benchmark.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_fa import boot_ci  # noqa: E402
from dreamchannel.data import hmc, sleepedf  # noqa: E402
from dreamchannel.detect.detectors import (FS, SaccadeChain, SmallCNN,  # noqa: E402
                                           TemplateMatch, events)
from dreamchannel.detect.synth import FAMILIES, inject  # noqa: E402
from dreamchannel.evaluation import poisson_rate_ci  # noqa: E402
from dreamchannel.realtime import SegNorm, running_scales  # noqa: E402

MIN_SEG_S = 60
RESAMPLE_LATENCY_S = 0.2
AMP_RANGE = (0.5, 2.5)


def prep(x, runs):
    """Running-normalised trace and the REM segments usable live."""
    rem = np.zeros(len(x), bool)
    for r in runs:
        rem[r] = True
    sx, sv, ready = running_scales(x, rem)
    z = np.where(ready, x / np.where(ready, sx, 1.0), 0.0)
    ok = rem & ready
    segs, i = [], 0
    edges = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
    for a, b in zip(edges[::2], edges[1::2]):
        if b - a >= MIN_SEG_S * FS:
            segs.append(slice(a, b))
    return {"z": z, "sv": np.where(ready, sv, 1.0), "segs": segs,
            "rem_s": sum(s.stop - s.start for s in segs) / FS}


def amp_for(z_seg, rng):
    f = float(np.exp(rng.uniform(*np.log(AMP_RANGE))))
    return float(np.percentile(np.abs(z_seg), 99) * f), f


def training_set(train, n_train, rng, families):
    W = SmallCNN.WIN
    Xp, Xn = [], []
    while len(Xp) < n_train // 2:
        n = train[rng.integers(len(train))]
        if not n["segs"]:
            continue
        s = n["segs"][rng.integers(len(n["segs"]))]
        seg = n["z"][s]
        if len(seg) < 20 * FS:
            continue
        a = int(rng.integers(0, len(seg) - 20 * FS))
        bg = seg[a:a + 20 * FS]
        amp, _ = amp_for(seg, rng)
        fam = families[0] if len(families) == 1 else families[rng.integers(len(families))]
        try:
            y, on, off = inject(bg, rng, amp, int(rng.integers(2, 4)),
                                clip_at=0.6 * amp if rng.random() < 0.3 else None,
                                family=fam, causal=True)
        except ValueError:
            continue
        end = int((off + rng.uniform(0, 0.5)) * FS)
        if end - W >= 0 and end <= len(y):
            Xp.append(y[end - W:end])
        b = int(rng.integers(0, len(seg) - W))
        Xn.append(seg[b:b + W])
    X = np.array(Xp + Xn[:len(Xp)])
    return X, np.r_[np.ones(len(Xp)), np.zeros(len(Xp))]


def lookahead_s(det):
    if isinstance(det, SmallCNN):
        return 0.5  # score sits 0.5 s before the end of its 4 s window
    if isinstance(det, TemplateMatch):
        return max(len(t) - len(t) // 2 for t in det.templates) / FS  # upper bound
    return 0.02  # peak picking needs one following sample


def score_segs(det, n):
    return [det.score(n["z"][s], SegNorm(n["sv"][s])) for s in n["segs"]]


def fa_table(dets, nights, thr, rng):
    rows = {}
    for det in dets:
        for tgt, t in thr[det.name].items():
            per = [sum(len(events(s, t)) for s in score_segs(det, n)) for n in nights]
            hours = [n["rem_s"] / 3600 for n in nights]
            H, k = sum(hours), int(sum(per))
            lo, hi = poisson_rate_ci(k, H)
            rows[f"{det.name}@{tgt}"] = {
                "detector": det.name, "target": tgt, "threshold": round(t, 3),
                "fa": k, "rem_hours": round(H, 2), "fa_per_h": round(k / H, 2),
                "poisson_ci95": [round(lo, 2), round(hi, 2)],
                "night_boot_ci95": boot_ci(per, hours, rng)}
    return rows


def main():
    rng = np.random.default_rng(0)
    d = ROOT / "data/raw/HMC"
    ids = [l.strip() for l in open(d / "picked.txt") if l.strip()]
    nights = []
    for sid in ids:
        x, runs = hmc.load_night(d / f"{sid}.edf", d / f"{sid}_sleepscoring.txt", causal=True)
        if runs:
            n = prep(x, runs)
            n["id"] = sid
            nights.append(n)
            print("HMC", sid, f"live REM {n['rem_s'] / 3600:.2f} h", flush=True)
    half = len(nights) // 2
    train, test = nights[:half], nights[half:]

    X, y = training_set(train, 12000, rng, ["base"])
    cnn = SmallCNN().fit(X, y)
    Xa, ya = training_set(train, 12000, np.random.default_rng(1), list(FAMILIES))
    cnn_all = SmallCNN().fit(Xa, ya)
    cnn_all.name = "cnn_all"
    dets = [SaccadeChain(causal=True), TemplateMatch(causal=True), cnn, cnn_all]

    # Calibration injections into test-night REM (z units).
    peak = {det.name: [] for det in dets}
    delay_raw = {det.name: [] for det in dets}
    clipped_flags = []
    for k in range(600):
        n = test[rng.integers(len(test))]
        s = n["segs"][rng.integers(len(n["segs"]))]
        seg_z, seg_v = n["z"][s], n["sv"][s]
        if len(seg_z) < 30 * FS:
            continue
        a = int(rng.integers(0, len(seg_z) - 30 * FS + 1))
        bg, vv = seg_z[a:a + 30 * FS], seg_v[a:a + 30 * FS]
        amp, _ = amp_for(seg_z, rng)
        clipped = k % 2 == 1
        yv, on, off = inject(bg, rng, amp, int(rng.integers(2, 5)),
                             clip_at=0.6 * amp if clipped else None, causal=True)
        win = slice(int(on * FS), min(len(yv), int((off + 1.0) * FS)))
        clipped_flags.append(clipped)
        for det in dets:
            sc = det.score(yv, SegNorm(vv))
            peak[det.name].append(float(sc[win].max()))
            delay_raw[det.name].append((sc, on, off))

    thr, delays = {}, {}
    for det in dets:
        plain = np.array(peak[det.name])[~np.array(clipped_flags)]
        thr[det.name] = {tgt: float(np.quantile(plain, 1 - tgt)) for tgt in (0.9, 0.7)}
        t = thr[det.name][0.9]
        ds = []
        for sc, on, off in delay_raw[det.name]:
            hit = np.flatnonzero(sc[int(on * FS):] >= t)
            if len(hit):
                ds.append(int(on * FS + hit[0]) / FS + lookahead_s(det)
                          + RESAMPLE_LATENCY_S - off)
        delays[det.name] = {"median_s": round(float(np.median(ds)), 2),
                            "p90_s": round(float(np.quantile(ds, 0.9)), 2),
                            "n_detected": len(ds)}

    hmc_rows = fa_table(dets, test, thr, rng)
    print("HMC test live REM h:", round(sum(n["rem_s"] for n in test) / 3600, 2))

    sd = ROOT / "data/raw/SleepEDF"
    snights = []
    for psg in sorted(sd.glob("SC4*-PSG.edf")):
        hyp = next(sd.glob(psg.name[:7] + "*-Hypnogram.edf"))
        x, runs, _ = sleepedf.load_night(psg, hyp, causal=True)
        if runs:
            n = prep(x, runs)
            n["id"] = psg.name[:6]
            snights.append(n)
    sedf_rows = fa_table(dets, snights, thr, rng)

    off_h = {(r["detector"], r["synthetic_sens_target"]): r["fa_per_hour"]
             for r in json.loads((ROOT / "results/fa_benchmark_hmc.json").read_text())["results"]}
    off_s = {(r["detector"], r["target"]): r["rem_fa_per_h"]
             for r in json.loads((ROOT / "results/fa_sleepedf.json").read_text())["rows"]}
    print(f"\n{'detector@target':22} {'HMC off':>8} {'HMC live':>9} {'boot CI':>14} "
          f"{'SEDF off':>9} {'SEDF live':>10} {'boot CI':>14}")
    for key, r in hmc_rows.items():
        s = sedf_rows[key]
        k = (r["detector"], r["target"])
        print(f"{key:22} {off_h.get(k, float('nan')):8} {r['fa_per_h']:9} "
              f"{str(r['night_boot_ci95']):>14} {off_s.get(k, float('nan')):9} "
              f"{s['fa_per_h']:10} {str(s['night_boot_ci95']):>14}")
    print("delays at 90% threshold:", delays)

    out = {"settings": {"causal_filters": True, "running_window_s": 900, "update_s": 30,
                        "warmup_s": 120, "resample_latency_s": RESAMPLE_LATENCY_S,
                        "rem_source": "technician-scored REM (stands in for live staging)"},
           "hmc_train": [n["id"] for n in train], "hmc_test": [n["id"] for n in test],
           "hmc": hmc_rows, "sleepedf": sedf_rows, "detection_delay_90": delays,
           "offline_reference": {"hmc": {f"{a}@{b}": v for (a, b), v in off_h.items()},
                                 "sleepedf": {f"{a}@{b}": v for (a, b), v in off_s.items()}}}
    out["thresholds"] = {name: {str(k): round(v, 3) for k, v in t.items()} for name, t in thr.items()}
    import torch
    torch.save(cnn.net.state_dict(), ROOT / "results/cnn_rt_hmc.pt")
    torch.save(cnn_all.net.state_dict(), ROOT / "results/cnn_all_rt_hmc.pt")
    (ROOT / "results/realtime_benchmark.json").write_text(json.dumps(out, indent=1))
    print("wrote results/realtime_benchmark.json")


if __name__ == "__main__":
    main()
