"""Exploratory (2026-12-22): every detection on TWC_USA, for each way of
removing the end-of-file artifact, with all saccade chains near it.
Checks itself against the stored registered and corrected results.
Writes twc_extract.json to the output folder (default results/revision_2026-12-22).
"""
import json
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results/revision_2026-12-22"

VARIANTS = {"registered": (0, 0), "corrected_2s_after_filter": (0, 2.0),
            "raw_first_1s": (1.0, 0), "raw_first_2s": (2.0, 0), "raw_first_5s": (5.0, 0)}


def one(member):
    import torch
    torch.set_num_threads(2)
    import score_twc_prompts as S
    from audit_fa import detectors
    from dreamchannel import revision as R
    from dreamchannel.detect.detectors import FS, Norm, events
    from dreamchannel.prompt_check import count_lr
    from dreamchannel.realtime import SegNorm, running_scales
    bench = json.loads((ROOT / "results/fa_benchmark_hmc.json").read_text())
    thr_off = {}
    for r in bench["results"]:
        thr_off.setdefault(r["detector"], {})[str(r["synthetic_sens_target"])] = r["threshold"]
    thr_rt = json.loads((ROOT / "results/realtime_benchmark.json").read_text())["thresholds"]
    z = zipfile.ZipFile(ROOT / "data/raw/TWC_USA/inner/TWC_USA.zip")
    raw, fs, prompts, _ = R.load_raw(z, member)
    if not prompts:
        return None
    out = {"case": Path(member).stem, "fs": fs, "prompts": prompts, "raw_s": len(raw) / fs, "v": {}}
    for vn, (rt, pt) in VARIANTS.items():
        for mode in ("offline", "realtime"):
            x, dur = R.prep(raw, fs, rt, pt, causal=mode == "realtime")
            if mode == "offline":
                nrm = Norm(x)
                sc = {n: d.score(x, nrm) for n, d in detectors().items()}
                thr, ready0, y = thr_off, 0.0, x
                nx, nv, sv = nrm.x, nrm.v, None
            else:
                sx, sv, ready = running_scales(x, np.ones(len(x), bool))
                y = np.where(ready, x / np.where(ready, sx, 1.0), 0.0)
                sc = {n: d.score(y, SegNorm(np.where(ready, sv, 1.0)))
                      for n, d in S.realtime_dets().items()}
                for s in sc.values():
                    s[~ready] = -np.inf
                thr, nx, nv = thr_rt, 1.0, float(np.nanmedian(sv)) or 1.0
                ready0 = float(np.argmax(ready) / FS) if ready.any() else dur
            ev = []
            for det, tt in thr.items():
                for tgt, t in tt.items():
                    for e in events(sc[det], t):
                        chs = R.chains(y, e, nx, nv)
                        b = R.longest(chs)
                        n0 = count_lr(y, e, type("N", (), {"x": nx, "v": nv})())
                        assert (None if b is None else b[2] // 2) == n0, (member, det, e)
                        d = {"det": det, "tgt": float(tgt), "t": e, "chains": chs}
                        if mode == "realtime":  # scale known at the event
                            d["chains_past"] = R.chains(y, e, 1.0, float(sv[int(round(e * FS))]))
                        ev.append(d)
            out["v"][f"{vn}|{mode}"] = {"dur": dur, "ready_from_s": ready0, "events": ev}
    print("done", member, flush=True)
    return out


def main():
    from dreamchannel.revision import low_priority
    low_priority()
    z = zipfile.ZipFile(ROOT / "data/raw/TWC_USA/inner/TWC_USA.zip")
    mem = sorted(n for n in z.namelist() if n.startswith("Data/PSG/") and n.endswith(".edf"))
    with ProcessPoolExecutor(2) as ex:
        cases = [c for c in ex.map(one, mem) if c]
    # Self-check: the same answer/control event counts as the stored runs.
    from dreamchannel.prompt_check import answer_windows, control_windows
    from score_twc_prompts import inside
    bad = n = 0
    for vn, f in (("registered", "twc_prompt_check.json"),
                  ("corrected_2s_after_filter", "twc_prompt_check_corrected.json")):
        ref = json.loads((ROOT / "results" / f).read_text())["per_case"]
        for key, rows in ref.items():
            mode, det, tgt = key.split("|")
            for r in rows:
                c = next(c for c in cases if c["case"] == r["case"])
                v = c["v"][f"{vn}|{mode}"]
                pt = [t for t, _ in c["prompts"]]
                aw, cw = answer_windows(pt, v["dur"]), control_windows(pt, v["dur"])
                E = [e["t"] for e in v["events"] if e["det"] == det and e["tgt"] == float(tgt)]
                n += 1
                bad += (sum(inside(e, aw) for e in E), sum(inside(e, cw) for e in E)) != (
                    r["ans_events"], r["ctl_events"])
    print(f"self-check against stored results: {n - bad} of {n} case rows match")
    assert not bad
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "twc_extract.json").write_text(json.dumps(
        {"label": "EXPLORATORY, added after the registered analysis, 2026-12-22",
         "variants": VARIANTS, "cases": cases}))


if __name__ == "__main__":
    main()
