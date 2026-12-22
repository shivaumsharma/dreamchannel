"""False alarms of the frozen detectors on the CAP Sleep Database: narcolepsy,
RBD and healthy controls from one clinical lab. Same pipeline as the Sleep-EDF
run (scripts/run_fa_sleepedf.py); nothing trained, tuned or recalibrated.
Exploratory, not registered: the analysis is fixed in docs/cap_plan.md, and
this script refuses to run unless the plan, this script and the loader match
the SHA-256 values listed at the end of the plan, or if results exist.

Download first: sh scripts/fetch_cap.sh
Usage: python -E -P scripts/run_fa_cap.py
Writes results/fa_cap.json and results/fa_cap.log.
"""
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_fa import boot_ci, detectors  # noqa: E402
from dreamchannel.data import cap  # noqa: E402
from dreamchannel.detect.detectors import (FS, Norm, SaccadeChain,  # noqa: E402
                                           SmallCNN, TemplateMatch, events)
from dreamchannel.evaluation import poisson_rate_ci  # noqa: E402
from run_realtime_benchmark import prep, score_segs  # noqa: E402

PLAN = ROOT / "docs/cap_plan.md"
OUT = ROOT / "results/fa_cap.json"
LOG = ROOT / "results/fa_cap.log"
HASH_MARK = "## SHA-256 of the fixed files"
WAKE_MARGIN_S = 1800  # as on Sleep-EDF
CLIP_LIMIT = 0.05


def sha(b: bytes) -> str:
    """SHA-256 with line endings normalised to LF (git may check out CRLF)."""
    return hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest()


def check_plan():
    """The plan body (text before HASH_MARK), this script and the loader must
    match the values listed after HASH_MARK. Returns the plan's commit."""
    text = PLAN.read_bytes().replace(b"\r\n", b"\n")
    body, tail = text.split(HASH_MARK.encode(), 1)
    want = dict((p, h) for h, p in re.findall(rb"([0-9a-f]{64})\s+(\S+)", tail))
    have = {b"docs/cap_plan.md": sha(body),  # the plan's text before HASH_MARK
            b"scripts/run_fa_cap.py": sha((ROOT / "scripts/run_fa_cap.py").read_bytes()),
            b"dreamchannel/data/cap.py": sha((ROOT / "dreamchannel/data/cap.py").read_bytes())}
    for k, h in have.items():
        if want.get(k, b"").decode() != h:
            sys.exit(f"hash mismatch for {k.decode()}: refusing to run")
    commit = subprocess.run(["git", "log", "-1", "--format=%H", "--", "docs/cap_plan.md"],
                            cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "docs/cap_plan.md",
                            "scripts/run_fa_cap.py", "dreamchannel/data/cap.py"],
                           cwd=ROOT, capture_output=True, text=True).stdout.strip()
    if not commit or dirty:
        sys.exit("plan, script and loader must be committed before the run")
    return commit


def rt_detectors():
    import torch
    d = {"saccade_chain": SaccadeChain(causal=True), "template": TemplateMatch(causal=True)}
    for name, f in (("cnn", "cnn_rt_hmc.pt"), ("cnn_all", "cnn_all_rt_hmc.pt")):
        c = SmallCNN()
        c.net.load_state_dict(torch.load(ROOT / "results" / f))
        c.net.eval()
        d[name] = c
    return d


def rate_row(dn, tgt, per, hours, rng):
    H, k = sum(hours), int(sum(per))
    return {"detector": dn, "target": tgt, "events": k, "rem_hours": round(H, 2),
            "fa_per_h": round(k / H, 2),
            "poisson_ci95": [round(v, 2) for v in poisson_rate_ci(k, H)],
            "night_boot_ci95": boot_ci(per, hours, rng)}


def score_night(rid, d, dets, rdets, thr, rthr):
    edf, txt = d / f"{rid}.edf", d / f"{rid}.txt"
    x, runs, ep = cap.load_night(edf, txt, rid)
    out = {"id": rid, "clip_frac": round(cap.clip_fraction(edf, rid), 4)}
    if not runs:
        out["no_rem"] = True
        return out
    sleep = [(a, b) for a, b, s in ep if s not in ("W", "MT", "unscored")]
    lo, hi = sleep[0][0] - WAKE_MARGIN_S, sleep[-1][1] + WAKE_MARGIN_S
    st = np.full(len(x), "", dtype="<U8")
    for a, b, s in ep:
        a, b = max(a, lo), min(b, hi)
        if b > a:
            st[int(a * FS):int(b * FS)] = s
    a, b = int(max(lo, 0) * FS), min(int(hi * FS), len(x))
    xs, sts = x[a:b], st[a:b]
    out["stage_h"] = {str(s): float((sts == s).sum() / FS / 3600) for s in set(sts[sts != ""])}
    rem = np.concatenate([x[r] for r in runs])
    nrem, nall = Norm(rem), Norm(xs)
    out["rem_h"] = len(rem) / FS / 3600
    out["rem_fa"], out["stage_fa"] = {}, {}
    for name, det in dets.items():
        rs = [det.score(x[r], nrem) for r in runs]
        full = det.score(xs, nall)
        for (dn, tgt), t in thr.items():
            if dn != name:
                continue
            key = f"{dn}@{tgt}"
            out["rem_fa"][key] = sum(len(events(s, t)) for s in rs)
            sf = {}
            for e in events(full, t):
                s = str(sts[min(int(e * FS), len(sts) - 1)]) or "unscored"
                sf[s] = sf.get(s, 0) + 1
            out["stage_fa"][key] = sf
    xc, runs_c, _ = cap.load_night(edf, txt, rid, causal=True)
    n = prep(xc, runs_c)
    out["rt_rem_h"] = float(n["rem_s"] / 3600)
    out["rt_fa"] = {}
    for name, det in rdets.items():
        sc = score_segs(det, n)
        for tgt, t in rthr[name].items():
            out["rt_fa"][f"{name}@{tgt}"] = sum(len(events(s, t)) for s in sc)
    return out


def group_rows(nights, thr, rthr):
    nights = [n for n in nights if not n.get("no_rem")]
    hours = [n["rem_h"] for n in nights]
    rng = np.random.default_rng(0)
    rows = [rate_row(dn, tgt, [n["rem_fa"][f"{dn}@{tgt}"] for n in nights], hours, rng)
            for (dn, tgt) in thr]
    stage_h = {}
    for n in nights:
        for s, h in n["stage_h"].items():
            stage_h[s] = stage_h.get(s, 0) + h
    for r in rows:
        key = f"{r['detector']}@{r['target']}"
        sf = {}
        for n in nights:
            for s, v in n["stage_fa"][key].items():
                sf[s] = sf.get(s, 0) + v
        r["whole_norm_by_stage"] = {s: round(sf.get(s, 0) / stage_h[s], 2) for s in sorted(stage_h)}
        r["whole_norm_all_stages"] = round(
            sum(v for k, v in sf.items() if k != "unscored") / sum(stage_h.values()), 2)
    rng = np.random.default_rng(0)
    rhours = [n["rt_rem_h"] for n in nights]
    rt = [rate_row(name, tgt, [n["rt_fa"][f"{name}@{tgt}"] for n in nights], rhours, rng)
          for name in rthr for tgt in rthr[name]]
    return {"nights": [n["id"] for n in nights], "n_nights": len(nights),
            "stage_hours": {k: round(v, 2) for k, v in stage_h.items()},
            "offline": rows, "realtime": rt}


def main():
    if OUT.exists():
        sys.exit(f"{OUT.name} exists: the run is done once")
    commit = check_plan()
    label = ("exploratory (not registered); analysis fixed in docs/cap_plan.md "
             f"at commit {commit} before the run")
    log = open(LOG, "w", encoding="utf-8")

    def say(*a):
        s = " ".join(str(v) for v in a)
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    say(label)
    bench = json.loads((ROOT / "results/fa_benchmark_hmc.json").read_text())
    thr = {(r["detector"], r["synthetic_sens_target"]): r["threshold"] for r in bench["results"]}
    rthr = {k: {float(t): v for t, v in d.items()} for k, d in
            json.loads((ROOT / "results/realtime_benchmark.json").read_text())["thresholds"].items()}
    dets, rdets = detectors(), rt_detectors()
    d = ROOT / "data/raw/CAP"
    per = {}
    for g, ids in cap.GROUPS.items():
        for rid in ids:
            per[rid] = score_night(rid, d, dets, rdets, thr, rthr)
            n = per[rid]
            say("done", rid, g, f"REM {n.get('rem_h', 0):.2f} h", f"clip {n['clip_frac']}")
    groups = {g: group_rows([per[r] for r in ids], thr, rthr) for g, ids in cap.GROUPS.items()}
    sens = {}
    for g in cap.PRIMARY:
        keep = [per[r] for r in cap.GROUPS[g] if per[r]["clip_frac"] <= CLIP_LIMIT]
        dropped = [r for r in cap.GROUPS[g] if per[r]["clip_frac"] > CLIP_LIMIT]
        sens[g] = {"dropped": dropped, **group_rows(keep, thr, rthr)}
    out = {"label": label,
           "dataset": "CAP Sleep Database 1.0.0 (PhysioNet, ODC-BY 1.0, doi:10.13026/C2VC79)",
           "primary_groups": cap.PRIMARY, "excluded": cap.EXCLUDED,
           "eog": "LOC minus ROC (bipolar ROC-LOC negated, or left minus right referential)",
           "groups": groups,
           "secondary_clip_le_5pct": sens,
           "per_night": per}
    OUT.write_text(json.dumps(out, indent=1))
    for g, r in groups.items():
        for row in r["offline"]:
            say(g, row["detector"], row["target"], row["events"], row["rem_hours"],
                row["fa_per_h"], row["poisson_ci95"], row["night_boot_ci95"])
    say("wrote", OUT.name)
    log.close()


if __name__ == "__main__":
    main()
