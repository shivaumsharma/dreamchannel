"""Step 2 check (v2 plan): do the frozen v1 detectors catch signals built from
REAL waking saccade shapes (Malta) as well as the synthetic base family?
Injections into held-out HMC test-night REM only; nothing touches TWC_USA.
Writes results/real_shape_compare.json.
Usage: python -E -P scripts/compare_real_shapes.py
"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from audit_fa import detectors  # noqa: E402
from dreamchannel.data.hmc import load_night  # noqa: E402
from dreamchannel.data.malta import cached_shapes  # noqa: E402
from dreamchannel.detect.detectors import FS, Norm  # noqa: E402
from dreamchannel.detect.synth import inject, set_real_shapes  # noqa: E402
from dreamchannel.prompt_check import count_lr  # noqa: E402

N = 300


def main():
    sh, _, gains = cached_shapes(ROOT / "data/raw/MaltaEOG/x/DATASET", ROOT / "data/derived/malta_shapes.npz")
    set_real_shapes(sh)
    thr = {(r["detector"], r["synthetic_sens_target"]): r["threshold"]
           for r in json.loads((ROOT / "results/fa_benchmark_hmc.json").read_text())["results"]}
    dets = detectors()
    d = ROOT / "data/raw/HMC"
    ids = [l.strip() for l in open(d / "picked.txt") if l.strip()][8:]
    nights = []
    for sid in ids:
        x, runs = load_night(d / f"{sid}.edf", d / f"{sid}_sleepscoring.txt")
        rem = np.concatenate([x[r] for r in runs])
        nights.append((x, runs, Norm(rem), np.percentile(np.abs(rem), 99)))
    out = {}
    for amp_mode in ("relative", "microvolts"):
        for fam in ("base", "real"):
            rng = np.random.default_rng(7)
            hits = {n: 0 for n in dets}; counts_ok = 0; total = 0
            for k in range(N):
                x, runs, nm, p99 = nights[rng.integers(len(nights))]
                r = runs[rng.integers(len(runs))]
                seg = x[r]
                if len(seg) < 30 * FS:
                    continue
                a = int(rng.integers(0, len(seg) - 30 * FS)); bg = seg[a:a + 30 * FS]
                if amp_mode == "relative":
                    amp = p99 * float(np.exp(rng.uniform(np.log(0.5), np.log(2.5))))
                else:  # real size: Malta gain x a 10-25 deg excursion
                    amp = float(rng.choice(list(gains.values()))) * rng.uniform(10, 25)
                n = int(rng.integers(2, 5))
                y, on, off = inject(bg, rng, amp, n, family=fam)
                total += 1
                for name, det in dets.items():
                    sc = det.score(y, nm)[int(on * FS):min(len(y), int((off + 1) * FS))]
                    if sc.max() >= thr[(name, 0.9)]:
                        hits[name] += 1
                c = count_lr(y, (on + off) / 2, nm)
                counts_ok += c == n
            out[f"{amp_mode}|{fam}"] = {"n": total, "sens_at_frozen_90": {k: round(v / total, 3) for k, v in hits.items()},
                                        "count_exact": round(counts_ok / total, 3)}
            print(amp_mode, fam, out[f"{amp_mode}|{fam}"], flush=True)
    out["note"] = "synthetic/real-shape injections into HMC REM; diagnostic only, never a headline result"
    (ROOT / "results/real_shape_compare.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
