"""Second false-alarm set: Sleep-EDF sleep-cassette, 20 healthy volunteers
aged 25-34, first night each. Frozen detectors, frozen HMC thresholds,
nothing trained or tuned here. Every night is held out.

Reports, per detector and threshold:
  - REM-only false alarms/h with REM normalisation (same as the HMC benchmark)
    with Poisson and night-level bootstrap CIs
  - whole-night normalisation, false alarms/h by stage (the TWC_USA scoring
    condition). Wake counts only within 30 min of the first and last sleep
    epoch: the cassette recordings run about 20 h, mostly daytime.

Usage: python -E -P scripts/run_fa_sleepedf.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_fa import boot_ci, detectors  # noqa: E402
from dreamchannel.data.sleepedf import load_night  # noqa: E402
from dreamchannel.detect.detectors import FS, Norm, events  # noqa: E402
from dreamchannel.evaluation import poisson_rate_ci  # noqa: E402

WAKE_MARGIN_S = 1800


def main():
    d = ROOT / "data/raw/SleepEDF"
    bench = json.loads((ROOT / "results/fa_benchmark_hmc.json").read_text())
    thr = {(r["detector"], r["synthetic_sens_target"]): r["threshold"] for r in bench["results"]}
    dets = detectors()
    rng = np.random.default_rng(0)
    psgs = sorted(d.glob("SC4*-PSG.edf"))
    nights, rem_h, per_night = [], [], {k: [] for k in thr}
    stage_fa, stage_h = {k: {} for k in thr}, {}
    for psg in psgs:
        hyp = next(d.glob(psg.name[:7] + "*-Hypnogram.edf"))
        x, runs, ep = load_night(psg, hyp)
        if not runs:
            print("no REM", psg.name)
            continue
        sleep = [(a, b) for a, b, s in ep if s != "W"]
        lo, hi = sleep[0][0] - WAKE_MARGIN_S, sleep[-1][1] + WAKE_MARGIN_S
        st = np.full(len(x), "", dtype="<U2")
        for a, b, s in ep:
            a, b = max(a, lo), min(b, hi)
            if b > a:
                st[int(a * FS):int(b * FS)] = s
        a, b = int(max(lo, 0) * FS), min(int(hi * FS), len(x))
        xs = x[a:b]  # the sleep period; whole-night normalisation over it
        sts = st[a:b]
        for s in set(sts[sts != ""]):
            stage_h[s] = stage_h.get(s, 0) + (sts == s).sum() / FS / 3600
        rem = np.concatenate([x[r] for r in runs])
        nrem, nall = Norm(rem), Norm(xs)
        nights.append(psg.name[:6])
        rem_h.append(len(rem) / FS / 3600)
        for name, det in dets.items():
            rs = [det.score(x[r], nrem) for r in runs]
            full = det.score(xs, nall)
            for (dn, tgt), t in thr.items():
                if dn != name:
                    continue
                per_night[(dn, tgt)].append(sum(len(events(s, t)) for s in rs))
                for e in events(full, t):
                    s = sts[min(int(e * FS), len(sts) - 1)] or "unscored"
                    stage_fa[(dn, tgt)][s] = stage_fa[(dn, tgt)].get(s, 0) + 1
        print("done", psg.name, f"REM {rem_h[-1]:.2f} h", flush=True)
    H = sum(rem_h)
    out = {"nights": nights, "rem_hours": round(H, 2),
           "stage_hours": {k: round(v, 2) for k, v in stage_h.items()}, "rows": []}
    for (dn, tgt) in thr:
        fa = per_night[(dn, tgt)]
        sf = stage_fa[(dn, tgt)]
        row = {"detector": dn, "target": tgt, "rem_fa": int(sum(fa)),
               "rem_fa_per_h": round(sum(fa) / H, 2),
               "rem_poisson_ci95": [round(v, 2) for v in poisson_rate_ci(int(sum(fa)), H)],
               "rem_night_boot_ci95": boot_ci(fa, rem_h, rng),
               "whole_norm_by_stage": {s: round(sf.get(s, 0) / stage_h[s], 2) for s in sorted(stage_h)},
               "whole_norm_all_stages": round(
                   sum(v for k, v in sf.items() if k != "unscored") / sum(stage_h.values()), 2)}
        out["rows"].append(row)
        print(row)
    (ROOT / "results/fa_sleepedf.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
