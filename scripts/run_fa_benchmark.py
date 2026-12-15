"""False alarms per hour of REM for three baseline detectors, on HELD-OUT
HMC nights (real REM, no deliberate signals).

Operating points come from synthetic signals injected into those held-out
nights: thresholds are set where synthetic sensitivity is 90% (and 70%).
Synthetic sensitivity is NOT a result; only the false-alarm rate on real REM
is. Real in-dream sensitivity waits for the TWC_USA / Donders labels.

Usage: python -E -P scripts/run_fa_benchmark.py [--nights N]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dreamchannel.data.hmc import OUT_FS, load_night  # noqa: E402
from dreamchannel.detect.detectors import (FS, Norm, SaccadeChain,  # noqa: E402
                                           SmallCNN, TemplateMatch, events)
from dreamchannel.detect.synth import FAMILIES, inject  # noqa: E402

assert FS == OUT_FS


def poisson_ci(k, hours):
    lo = 0.0 if k == 0 else chi2.ppf(0.025, 2 * k) / 2
    return lo / hours, chi2.ppf(0.975, 2 * k + 2) / 2 / hours


AMP_RANGE = (0.5, 2.5)


def amp_for(z_rem, rng):
    """Synthetic amplitude: 0.5-2.5x the 99th percentile of |trace| in REM,
    log-uniform. The low end is as small as large ordinary REM movements; the
    high end is "full-scale". An assumption, so sensitivity is reported
    separately for small (<1x) and large (>=1x) signals."""
    f = float(np.exp(rng.uniform(*np.log(AMP_RANGE))))
    return float(np.percentile(np.abs(z_rem), 99) * f), f


def training_set(train, n_train, rng, families):
    """Synthetic signals in TRAIN-night REM vs plain REM windows."""
    W = SmallCNN.WIN
    Xp, Xn = [], []
    while len(Xp) < n_train // 2:
        n = train[rng.integers(len(train))]
        r = n["runs"][rng.integers(len(n["runs"]))]
        seg = n["x"][r]
        if len(seg) < 20 * FS:
            continue
        a = int(rng.integers(0, len(seg) - 20 * FS))
        bg = seg[a:a + 20 * FS] / n["norm"].x
        amp, _ = amp_for(seg / n["norm"].x, rng)
        fam = families[0] if len(families) == 1 else families[rng.integers(len(families))]
        try:
            y, on, off = inject(bg, rng, amp, int(rng.integers(2, 4)),
                                clip_at=0.6 * amp if rng.random() < 0.3 else None,
                                family=fam)
        except ValueError:  # a slow family longer than the window
            continue
        end = int((off + rng.uniform(0, 0.5)) * FS)
        if end - W >= 0 and end <= len(y):
            Xp.append(y[end - W:end])
        b = int(rng.integers(0, len(seg) - W))
        Xn.append(seg[b:b + W] / n["norm"].x)
    X = np.array(Xp + Xn[:len(Xp)])
    return X, np.r_[np.ones(len(Xp)), np.zeros(len(Xp))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nights", type=int, default=40)
    ap.add_argument("--n-inject", type=int, default=600)
    ap.add_argument("--n-train", type=int, default=12000)
    args = ap.parse_args()
    rng = np.random.default_rng(0)

    d = ROOT / "data/raw/HMC"
    ids = [l.strip() for l in open(d / "picked.txt") if l.strip()][:args.nights]
    nights = []
    for sid in ids:
        x, runs = load_night(d / f"{sid}.edf", d / f"{sid}_sleepscoring.txt")
        if not runs:
            continue
        rem = np.concatenate([x[r] for r in runs])
        nights.append({"id": sid, "x": x, "runs": runs, "norm": Norm(rem),
                       "rem_s": len(rem) / FS})
    half = len(nights) // 2
    train, test = nights[:half], nights[half:]
    print(f"nights with REM: {len(nights)} (train {len(train)}, test {len(test)}); "
          f"test REM {sum(n['rem_s'] for n in test) / 3600:.1f} h")

    X, yl = training_set(train, args.n_train, rng, ["base"])
    dets = [SaccadeChain(), TemplateMatch(), SmallCNN().fit(X, yl)]
    print(f"CNN trained on {len(X)} windows from training nights")
    # Secondary, pre-registered 2026-12-14 before any labels: the same CNN
    # trained on every synthetic shape family (registered as secondary, 2026-12-14).
    # Own RNG, so the primary detectors' numbers are unchanged.
    Xa, ya = training_set(train, args.n_train, np.random.default_rng(1), list(FAMILIES))
    cnn_all = SmallCNN().fit(Xa, ya)
    cnn_all.name = "cnn_all"
    dets.append(cnn_all)

    # Clean test REM: scores for false alarms.
    clean = {det.name: [] for det in dets}
    for n in test:
        for r in n["runs"]:
            for det in dets:
                clean[det.name].append(det.score(n["x"][r], n["norm"]))
    test_hours = sum(n["rem_s"] for n in test) / 3600

    # Synthetic injections into test REM: per-injection max score.
    inj = {det.name: {"plain": [], "clipped": []} for det in dets}
    factors = {"plain": [], "clipped": []}
    for k in range(args.n_inject):
        n = test[rng.integers(len(test))]
        r = n["runs"][rng.integers(len(n["runs"]))]
        seg = n["x"][r]
        a = int(rng.integers(0, max(1, len(seg) - 30 * FS)))
        bg = seg[a:a + 30 * FS]
        if len(bg) < 30 * FS:
            continue
        z = seg / n["norm"].x
        amp, f = amp_for(z, rng)
        amp *= n["norm"].x
        clipped = k % 2 == 1
        factors["clipped" if clipped else "plain"].append(f)
        y, on, off = inject(bg, rng, amp, int(rng.integers(2, 5)),
                            clip_at=0.6 * amp if clipped else None)
        win = slice(int(on * FS), min(len(y), int((off + 1.0) * FS)))
        for det in dets:
            inj[det.name]["clipped" if clipped else "plain"].append(
                float(det.score(y, n["norm"])[win].max()))

    results = []
    for det in dets:
        plain = np.array(inj[det.name]["plain"])
        clip = np.array(inj[det.name]["clipped"])
        small = np.array(factors["plain"]) < 1.0
        for target in (0.9, 0.7):
            thr = float(np.quantile(plain, 1 - target))
            fa = sum(len(events(s, thr)) for s in clean[det.name])
            lo, hi = poisson_ci(fa, test_hours)
            row = {"detector": det.name, "synthetic_sens_target": target,
                   "threshold": round(thr, 3), "false_alarms": fa,
                   "fa_per_hour": round(fa / test_hours, 2),
                   "fa_ci95": [round(lo, 2), round(hi, 2)],
                   "synthetic_sens_small": round(float((plain[small] >= thr).mean()), 3),
                   "synthetic_sens_large": round(float((plain[~small] >= thr).mean()), 3),
                   "synthetic_sens_clipped": round(float((clip >= thr).mean()), 3)}
            results.append(row)
            print({k: (v if not isinstance(v, list) else [float(x) for x in v])
                   for k, v in row.items()})
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    import torch
    torch.save(dets[2].net.state_dict(), out / "cnn_hmc.pt")  # frozen for TWC test
    torch.save(dets[3].net.state_dict(), out / "cnn_all_hmc.pt")  # secondary
    (out / "fa_benchmark_hmc.json").write_text(json.dumps({
        "nights_train": [n["id"] for n in train],
        "nights_test": [n["id"] for n in test],
        "test_rem_hours": round(test_hours, 2), "amp_range_x_p99": AMP_RANGE,
        "results": results}, indent=2, default=float))


if __name__ == "__main__":
    main()
