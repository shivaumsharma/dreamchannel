"""Audit of the HMC false-alarm benchmark (frozen detectors and thresholds,
held-out test nights only). Two questions:

1. Night-to-night spread: per-night false-alarm rates and a night-level
   bootstrap CI, which is honest about clustering (the Poisson CI assumes
   every hour is independent).
2. The TWC_USA condition: TWC has no sleep staging, so its scoring normalises
   over the WHOLE recording and counts false alarms in every stage. Here the
   same detectors run with whole-night normalisation and false alarms are
   split by technician-scored stage (W, N1, N2, N3, R).

Usage: python -E -P scripts/audit_fa.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dreamchannel.data.hmc import load_night, stage_epochs  # noqa: E402
from dreamchannel.detect.detectors import (FS, Norm, SaccadeChain,  # noqa: E402
                                           SmallCNN, TemplateMatch, events)


def detectors():
    import torch
    d = {"saccade_chain": SaccadeChain(), "template": TemplateMatch()}
    for name, f in (("cnn", "cnn_hmc.pt"), ("cnn_all", "cnn_all_hmc.pt")):
        c = SmallCNN()
        c.net.load_state_dict(torch.load(ROOT / "results" / f))
        c.net.eval()
        d[name] = c
    return d


def boot_ci(fa, hours, rng, n=4000):
    fa, hours = np.asarray(fa, float), np.asarray(hours, float)
    idx = rng.integers(0, len(fa), (n, len(fa)))
    r = fa[idx].sum(1) / hours[idx].sum(1)
    return [round(float(np.quantile(r, 0.025)), 2), round(float(np.quantile(r, 0.975)), 2)]


def main():
    bench = json.loads((ROOT / "results/fa_benchmark_hmc.json").read_text())
    thr = {(r["detector"], r["synthetic_sens_target"]): r["threshold"] for r in bench["results"]}
    dets = detectors()
    rng = np.random.default_rng(0)
    d = ROOT / "data/raw/HMC"
    per_night = {k: [] for k in thr}       # REM-only, REM normalisation
    rem_hours = []
    stage_fa = {k: {} for k in thr}        # whole-night normalisation
    stage_h = {}
    for sid in bench["nights_test"]:
        x, runs = load_night(d / f"{sid}.edf", d / f"{sid}_sleepscoring.txt")
        rem = np.concatenate([x[r] for r in runs])
        nrem, nall = Norm(rem), Norm(x)
        rem_hours.append(len(rem) / FS / 3600)
        ep = stage_epochs(d / f"{sid}_sleepscoring.txt")
        st = np.full(len(x), "", dtype="<U2")
        for a, b, s in ep:
            st[int(a * FS):int(b * FS)] = s
        for s in set(st[st != ""]):
            stage_h[s] = stage_h.get(s, 0) + (st == s).sum() / FS / 3600
        for name, det in dets.items():
            rem_scores = [det.score(x[r], nrem) for r in runs]
            full = det.score(x, nall)
            for (dn, tgt), t in thr.items():
                if dn != name:
                    continue
                per_night[(dn, tgt)].append(sum(len(events(s, t)) for s in rem_scores))
                for e in events(full, t):
                    s = st[min(int(e * FS), len(st) - 1)] or "unscored"
                    stage_fa[(dn, tgt)][s] = stage_fa[(dn, tgt)].get(s, 0) + 1
        print("done", sid, flush=True)
    out = {"nights": bench["nights_test"], "rem_hours": [round(h, 3) for h in rem_hours],
           "stage_hours": {k: round(v, 2) for k, v in stage_h.items()}, "rows": []}
    for (dn, tgt) in thr:
        fa = per_night[(dn, tgt)]
        rates = [f / h for f, h in zip(fa, rem_hours)]
        sf = stage_fa[(dn, tgt)]
        row = {"detector": dn, "target": tgt, "rem_fa_total": int(sum(fa)),
               "rem_fa_per_h": round(sum(fa) / sum(rem_hours), 2),
               "rem_fa_night_boot_ci95": boot_ci(fa, rem_hours, rng),
               "per_night_rate": [round(r, 2) for r in rates],
               "whole_norm_fa_per_h_by_stage": {s: round(sf.get(s, 0) / stage_h[s], 2)
                                               for s in sorted(stage_h)},
               "whole_norm_fa_per_h_all_stages": round(
                   sum(v for k, v in sf.items() if k != "unscored") / sum(stage_h.values()), 2)}
        out["rows"].append(row)
        print(row)
    (ROOT / "results/audit_fa_hmc.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
