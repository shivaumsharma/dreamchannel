"""Label-free sensitivity check on TWC_USA (replaces blind hand labels).
Registered in docs/osf_preregistration.md before it was ever run.
Run it ONCE. Rules are in dreamchannel/prompt_check.py.

Primary (CNN, 90% synthetic-sensitivity threshold, offline pipeline):
  P1  detections per minute in answer windows vs control windows:
      rate ratio and excess detections (= estimated responses found),
      with a case-level bootstrap 95% CI.
  P2  arithmetic agreement: detections in answer windows whose left-right
      count equals the owning prompt's correct answer, vs a permutation
      null (answers shuffled across those prompts, 10,000 times).
Secondary: the same for every detector and both thresholds; the real-time
pipeline; detections in the 60 s before each answer burst (where the
lucidity signal usually falls) vs control rate.
Reference (descriptive only): Konkoly et al. 2021, Table 2, USA: 31 trials in
signal-verified lucid REM, 6 correct, 1 incorrect, 5 ambiguous, 19 none.

Writes results/twc_prompt_check.json.
Usage: python -E -P scripts/score_twc_prompts.py
"""
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_fa import detectors  # noqa: E402
from dreamchannel.data.twc import load_case  # noqa: E402
from dreamchannel.detect.detectors import (FS, Norm, SaccadeChain,  # noqa: E402
                                           SmallCNN, TemplateMatch, events)
from dreamchannel.prompt_check import (ANSWER_S, answer_windows, control_windows,  # noqa: E402
                                       correct_answer, count_lr, owning_prompt)
from dreamchannel.realtime import SegNorm, running_scales  # noqa: E402

PRE_S = 60.0
N_BOOT, N_PERM = 4000, 10000
EXPERT_USA = {"trials": 31, "correct": 6, "incorrect": 1, "ambiguous": 5, "none": 19}


def inside(t, spans):
    return any(a <= t < b for a, b in spans)


def realtime_dets():
    import torch
    d = {"saccade_chain": SaccadeChain(causal=True), "template": TemplateMatch(causal=True)}
    for name, f in (("cnn", "cnn_rt_hmc.pt"), ("cnn_all", "cnn_all_rt_hmc.pt")):
        c = SmallCNN()
        c.net.load_state_dict(torch.load(ROOT / "results" / f))
        c.net.eval()
        d[name] = c
    return d


def per_case(z, member, case_no, pipelines):
    rows = []
    for mode, dets, thr in pipelines:
        traces, clip, prompts, _, dur = load_case(z, member, causal=(mode == "realtime"))
        x = traces["heog"]
        if mode == "offline":
            norm = Norm(x)  # whole recording: TWC_USA has no staging
            scores = {n: d.score(x, norm) for n, d in dets.items()}
            cnorm = norm
        else:
            sx, sv, ready = running_scales(x, np.ones(len(x), bool))
            zx = np.where(ready, x / np.where(ready, sx, 1.0), 0.0)
            scores = {n: d.score(zx, SegNorm(np.where(ready, sv, 1.0))) for n, d in dets.items()}
            for s in scores.values():
                s[~ready] = -np.inf
            x, cnorm = zx, type("N", (), {"x": 1.0, "v": float(np.nanmedian(sv)) or 1.0})()
        ptimes = [t for t, _ in prompts]
        aw, cw = answer_windows(ptimes, dur), control_windows(ptimes, dur)
        pre = [(max(0.0, a - PRE_S), a) for a, _ in aw]
        pre = [(a, b) for a, b in pre if not any(a < y and b > xx for xx, y in aw)]
        for name, tt in thr.items():
            for tgt, t in tt.items():
                ev = events(scores[name], t)
                ans = [e for e in ev if inside(e, aw)]
                matches = []
                for e in ans:
                    own = owning_prompt(e, prompts)
                    if own is None:
                        continue
                    matches.append({"count": count_lr(x, e, cnorm),
                                    "answer": correct_answer(case_no, own[1]),
                                    "clipped": bool(clip[int(e * FS) - 4 * FS:int(e * FS) + 4 * FS].any())})
                rows.append({"mode": mode, "detector": name, "target": float(tgt),
                             "ans_events": len(ans), "ans_min": sum(b - a for a, b in aw) / 60,
                             "ctl_events": sum(inside(e, cw) for e in ev),
                             "ctl_min": sum(b - a for a, b in cw) / 60,
                             "pre_events": sum(inside(e, pre) for e in ev),
                             "pre_min": sum(b - a for a, b in pre) / 60,
                             "n_prompts": len(prompts), "matches": matches})
    return rows


def summarise(rows, rng):
    A = np.array([r["ans_events"] for r in rows], float); Am = np.array([r["ans_min"] for r in rows])
    C = np.array([r["ctl_events"] for r in rows], float); Cm = np.array([r["ctl_min"] for r in rows])
    P = np.array([r["pre_events"] for r in rows], float); Pm = np.array([r["pre_min"] for r in rows])

    def stats(idx):
        ra = A[idx].sum() / max(Am[idx].sum(), 1e-9)
        rc = C[idx].sum() / max(Cm[idx].sum(), 1e-9)
        return ra, rc, (ra - rc) * Am[idx].sum()
    ra, rc, ex = stats(np.arange(len(rows)))
    boots = np.array([stats(rng.integers(0, len(rows), len(rows))) for _ in range(N_BOOT)])
    ms = [m for r in rows for m in r["matches"]]
    counts = np.array([-1 if m["count"] is None else m["count"] for m in ms])
    answers = np.array([m["answer"] for m in ms])
    k = int((counts == answers).sum())
    null = np.array([(counts == rng.permutation(answers)).sum() for _ in range(N_PERM)]) if len(ms) else np.zeros(1)
    return {"answer_events": int(A.sum()), "answer_minutes": round(float(Am.sum()), 1),
            "control_events": int(C.sum()), "control_minutes": round(float(Cm.sum()), 1),
            "rate_answer_per_min": round(ra, 4), "rate_control_per_min": round(rc, 4),
            "rate_ratio": round(ra / rc, 2) if rc > 0 else None,
            "excess_detections": round(ex, 1),
            "excess_ci95": [round(float(np.quantile(boots[:, 2], q)), 1) for q in (0.025, 0.975)],
            "pre_burst_rate_per_min": round(float(P.sum() / max(Pm.sum(), 1e-9)), 4),
            "arith_events": len(ms), "arith_exact_matches": k,
            "arith_null_mean": round(float(null.mean()), 2),
            "arith_perm_p": round(float((null >= k).mean()), 4),
            "count_distribution": {int(c): int((counts == c).sum()) for c in np.unique(counts)},
            "clipped_share": round(float(np.mean([m["clipped"] for m in ms])), 3) if ms else None}


def main():
    rng = np.random.default_rng(2026)
    bench = json.loads((ROOT / "results/fa_benchmark_hmc.json").read_text())
    thr_off = {}
    for r in bench["results"]:
        thr_off.setdefault(r["detector"], {})[r["synthetic_sens_target"]] = r["threshold"]
    rt = json.loads((ROOT / "results/realtime_benchmark.json").read_text())["thresholds"]
    pipelines = [("offline", detectors(), thr_off), ("realtime", realtime_dets(), rt)]
    z = zipfile.ZipFile(ROOT / "data/raw/TWC_USA/inner/TWC_USA.zip")
    cases = sorted(n for n in z.namelist() if n.startswith("Data/PSG/") and n.endswith(".edf"))
    by_key = {}
    for member in cases:
        case = Path(member).stem
        rows = per_case(z, member, int(case[4:6]), pipelines)
        if rows and rows[0]["n_prompts"] == 0:
            continue
        for r in rows:
            r["case"] = case
            by_key.setdefault((r["mode"], r["detector"], r["target"]), []).append(r)
        print("done", case, flush=True)
    out = {"expert_reference_usa_table2": EXPERT_USA, "answer_window_s": ANSWER_S, "results": []}
    for (mode, det, tgt), rows in sorted(by_key.items()):
        s = summarise(rows, rng)
        s.update({"mode": mode, "detector": det, "target": tgt, "cases": len(rows)})
        out["results"].append(s)
        print(mode, det, tgt, {k: s[k] for k in ("rate_ratio", "excess_detections", "excess_ci95",
                                                 "arith_exact_matches", "arith_null_mean", "arith_perm_p")})
    out["per_case"] = {f"{m}|{d}|{t}": [{k: v for k, v in r.items() if k != "matches"} for r in rows]
                       for (m, d, t), rows in by_key.items()}
    (ROOT / "results/twc_prompt_check.json").write_text(json.dumps(out, indent=1, default=float))
    print("wrote results/twc_prompt_check.json")


if __name__ == "__main__":
    if (ROOT / "results/twc_prompt_check.json").exists():
        sys.exit("results/twc_prompt_check.json exists: this check is run once only.")
    main()
