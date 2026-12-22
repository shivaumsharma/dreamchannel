"""Extra held-out false-alarm test: the HMC nights never used so far (all
except the 16 in data/raw/HMC/picked.txt). Frozen detectors, frozen HMC
thresholds, nothing trained or tuned. REM-only normalisation, as in the
HMC benchmark. Added after review; not part of the registration.

Download first: sh scripts/fetch_hmc_extra.sh
Usage: python -E -P scripts/run_fa_hmc_extra.py
Writes results/fa_hmc_extra.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_fa import boot_ci, detectors  # noqa: E402
from dreamchannel.data.hmc import load_night  # noqa: E402
from dreamchannel.detect.detectors import FS, Norm, events  # noqa: E402
from dreamchannel.evaluation import poisson_rate_ci  # noqa: E402


def main():
    d = ROOT / "data/raw/HMC_extra"
    used = {l.strip() for l in open(ROOT / "data/raw/HMC/picked.txt") if l.strip()}
    bench = json.loads((ROOT / "results/fa_benchmark_hmc.json").read_text())
    thr = {(r["detector"], r["synthetic_sens_target"]): r["threshold"] for r in bench["results"]}
    dets = detectors()
    rng = np.random.default_rng(0)
    ids = sorted(p.stem for p in d.glob("SN*.edf") if p.stem not in used
                 and (d / f"{p.stem}_sleepscoring.txt").exists())
    nights, no_rem, rem_h, per_night = [], [], [], {k: [] for k in thr}
    for sid in ids:
        x, runs = load_night(d / f"{sid}.edf", d / f"{sid}_sleepscoring.txt")
        if not runs:
            no_rem.append(sid)
            continue
        rem = np.concatenate([x[r] for r in runs])
        norm = Norm(rem)
        nights.append(sid)
        rem_h.append(len(rem) / FS / 3600)
        for name, det in dets.items():
            rs = [det.score(x[r], norm) for r in runs]
            for (dn, tgt), t in thr.items():
                if dn == name:
                    per_night[(dn, tgt)].append(sum(len(events(s, t)) for s in rs))
        print("done", sid, f"REM {rem_h[-1]:.2f} h", flush=True)
    H = sum(rem_h)
    out = {"note": "Extra held-out HMC nights; frozen detectors and thresholds. Added after review.",
           "nights": nights, "nights_without_rem": no_rem, "rem_hours": round(H, 2),
           "rem_hours_per_night": [round(h, 3) for h in rem_h], "rows": []}
    for (dn, tgt) in thr:
        fa = per_night[(dn, tgt)]
        row = {"detector": dn, "target": tgt, "rem_fa": int(sum(fa)),
               "rem_fa_per_h": round(sum(fa) / H, 2),
               "rem_poisson_ci95": [round(v, 2) for v in poisson_rate_ci(int(sum(fa)), H)],
               "rem_night_boot_ci95": boot_ci(fa, rem_h, rng),
               "per_night": [int(v) for v in fa]}
        out["rows"].append(row)
        print({k: v for k, v in row.items() if k != "per_night"})
    (ROOT / "results/fa_hmc_extra.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
