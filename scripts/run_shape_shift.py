"""Held-out-shape stress test for the CNN (synthetic sensitivity only; a
robustness check, never a headline number).

Question: does the CNN's advantage survive signal shapes it never saw?

Every detector is compared at the SAME false-alarm rate on real held-out
HMC REM (threshold set so it makes FA_PER_H false alarms per hour there),
then scored on synthetic signals of each shape family injected into that
REM. Configurations:

  cnn_base       trained on "base" only (the frozen benchmark CNN's recipe)
  cnn_all        trained on every family (in-distribution upper bound)
  cnn_lofo       for each family F: trained on all families except F,
                 tested on F (the real out-of-distribution question)
  saccade_chain, template   not trained: shape-agnostic reference points

Usage: python -E -P scripts/run_shape_shift.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dreamchannel.data.hmc import load_night  # noqa: E402
from dreamchannel.detect.detectors import (FS, Norm, SaccadeChain,  # noqa: E402
                                           SmallCNN, TemplateMatch, events)
from dreamchannel.detect.synth import FAMILIES, inject  # noqa: E402

FA_PER_H = (1.0, 5.0)
N_TRAIN = 8000
N_TEST_PER_FAMILY = 150
AMP_RANGE = (0.5, 2.5)


def amp_factor(rng):
    return float(np.exp(rng.uniform(*np.log(AMP_RANGE))))


def load(ids):
    d = ROOT / "data/raw/HMC"
    out = []
    for sid in ids:
        x, runs = load_night(d / f"{sid}.edf", d / f"{sid}_sleepscoring.txt")
        if runs:
            rem = np.concatenate([x[r] for r in runs])
            out.append({"x": x, "runs": runs, "norm": Norm(rem),
                        "p99": float(np.percentile(np.abs(rem / Norm(rem).x), 99)),
                        "rem_s": len(rem) / FS})
    return out


def train_cnn(train, families, rng):
    W = SmallCNN.WIN
    Xp, Xn = [], []
    while len(Xp) < N_TRAIN // 2:
        n = train[rng.integers(len(train))]
        seg = n["x"][n["runs"][rng.integers(len(n["runs"]))]]
        if len(seg) < 20 * FS:
            continue
        a = int(rng.integers(0, len(seg) - 20 * FS))
        bg = seg[a:a + 20 * FS] / n["norm"].x
        amp = n["p99"] * amp_factor(rng)
        fam = families[rng.integers(len(families))]
        try:
            y, on, off = inject(bg, rng, amp, int(rng.integers(2, 4)),
                                clip_at=0.6 * amp if rng.random() < 0.3 else None,
                                family=fam)
        except ValueError:
            continue
        end = int((off + rng.uniform(0, 0.5)) * FS)
        if W <= end <= len(y):
            Xp.append(y[end - W:end])
        b = int(rng.integers(0, len(seg) - W))
        Xn.append(seg[b:b + W] / n["norm"].x)
    X = np.array(Xp + Xn[:len(Xp)])
    y = np.r_[np.ones(len(Xp)), np.zeros(len(Xp))]
    return SmallCNN().fit(X, y)


def threshold_for_rate(clean_scores, hours, rate):
    """Lowest threshold whose false-alarm rate on clean REM is <= rate."""
    allv = np.concatenate([s[np.isfinite(s)] for s in clean_scores])
    lo, hi = float(np.quantile(allv, 0.5)), float(allv.max()) + 1e-6
    for _ in range(40):
        mid = (lo + hi) / 2
        fa = sum(len(events(s, mid)) for s in clean_scores) / hours
        lo, hi = (mid, hi) if fa > rate else (lo, mid)
    return hi


def make_tests(test, rng):
    """Same injected trials for every detector: {family: [(y, night, win)]}."""
    trials = {}
    for fam in FAMILIES:
        rows = []
        while len(rows) < N_TEST_PER_FAMILY:
            n = test[rng.integers(len(test))]
            seg = n["x"][n["runs"][rng.integers(len(n["runs"]))]]
            if len(seg) < 30 * FS:
                continue
            a = int(rng.integers(0, len(seg) - 30 * FS))
            bg = seg[a:a + 30 * FS]
            amp = n["p99"] * amp_factor(rng) * n["norm"].x
            try:
                y, on, off = inject(bg, rng, amp, int(rng.integers(2, 5)), family=fam)
            except ValueError:
                continue
            rows.append((y, n, slice(int(on * FS), min(len(y), int((off + 1.0) * FS)))))
        trials[fam] = rows
    return trials


def evaluate(det, test, hours, trials, families=FAMILIES):
    clean = [det.score(n["x"][r], n["norm"]) for n in test for r in n["runs"]]
    peak = {fam: np.array([det.score(y, n["norm"])[w].max() for y, n, w in trials[fam]])
            for fam in families}
    out = {}
    for rate in FA_PER_H:
        thr = threshold_for_rate(clean, hours, rate)
        out[rate] = {fam: float((peak[fam] >= thr).mean()) for fam in families}
    return out


def main():
    rng = np.random.default_rng(7)
    ids = [l.strip() for l in open(ROOT / "data/raw/HMC/picked.txt") if l.strip()]
    nights = load(ids)
    half = len(nights) // 2
    train, test = nights[:half], nights[half:]  # same split as the benchmark
    hours = sum(n["rem_s"] for n in test) / 3600
    print(f"train {len(train)} nights, test {len(test)} nights, {hours:.1f} h REM")
    trials = make_tests(test, rng)

    res = {}
    for det in (SaccadeChain(), TemplateMatch()):
        res[det.name] = evaluate(det, test, hours, trials)
        print(det.name, res[det.name])
    res["cnn_base"] = evaluate(train_cnn(train, ["base"], rng), test, hours, trials)
    print("cnn_base", res["cnn_base"])
    res["cnn_all"] = evaluate(train_cnn(train, list(FAMILIES), rng), test, hours, trials)
    print("cnn_all", res["cnn_all"])
    lofo = {rate: {} for rate in FA_PER_H}
    for fam in FAMILIES:
        others = [f for f in FAMILIES if f != fam]
        r = evaluate(train_cnn(train, others, rng), test, hours, trials, [fam])
        for rate in FA_PER_H:
            lofo[rate][fam] = r[rate][fam]
        print("cnn_lofo", fam, {k: v[fam] for k, v in r.items()})
    res["cnn_lofo"] = lofo

    (ROOT / "results/shape_shift.json").write_text(json.dumps(
        {"fa_per_h": FA_PER_H, "n_test_per_family": N_TEST_PER_FAMILY,
         "test_rem_hours": round(hours, 2), "results": res}, indent=2))
    for rate in FA_PER_H:
        print(f"\nsynthetic sensitivity at {rate} FA/h on real REM")
        print(f"{'family':16}" + "".join(f"{k:>14}" for k in res))
        for fam in FAMILIES:
            print(f"{fam:16}" + "".join(f"{res[k][rate][fam]:14.2f}" for k in res))


if __name__ == "__main__":
    main()
