"""Exploratory A5 (2026-12-22, simulated): time-ordered replay of alarm
streams with one active session and a lockout. Alarm streams are the frozen
CNN's real alarms on the 134 further HMC nights at several thresholds, and
Poisson streams of the same rate for comparison. Writes a5_replay.json.
"""
import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT)]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results/revision_2026-12-22"
from dreamchannel.replay import US_MATH, ReplayParams, replay  # noqa: E402
from dreamchannel.revision import low_priority  # noqa: E402

N = 10000
BASE = ReplayParams()
SCEN = {"base": BASE,
        **{f"sens_open={v}": replace(BASE, sens_open=v) for v in (0.5, 1.0)},
        **{f"sens_answer={v}": replace(BASE, sens_answer=v) for v in (0.5, 1.0)},
        **{f"count_acc={v}": replace(BASE, count_acc=v) for v in (0.8, 0.9)},
        **{f"p_emit={v}": replace(BASE, p_emit=v) for v in (0.0, 0.25, 0.5, 0.75)},
        "us_math_rates": replace(BASE, rates=US_MATH),
        **{f"lockout_s={v}": replace(BASE, lockout_s=v) for v in (0.0, 300.0)},
        **{f"cap_s={v}": replace(BASE, cap_s=v) for v in (120.0, 300.0)}}


def streams():
    D = json.loads((OUT / "hmc_alarm_times.json").read_text())
    total, S = sum(n["rem_s"] for n in D["nights"]), {}
    for key in D["nights"][0]["alarms"]:
        off, t = 0.0, []
        for n in D["nights"]:
            t += [off + x for x in n["alarms"][key]]
            off += n["rem_s"]
        S[key] = sorted(t)
    return S, total


def cell(a):
    kind, key, scen, votes = a
    S, total = streams()
    s = [x for x in S[key]]
    if kind == "poisson":
        r, m = random.Random(7), len(s)
        s = sorted(r.uniform(0, total) for _ in range(m))
    res = replay(s, total, replace(SCEN[scen], votes=votes), N, seed=2026)
    return {"stream": kind, "source": key, "fa_per_h": round(len(s) / total * 3600, 3),
            "scenario": scen, "votes": votes, **res}


def main():
    low_priority()
    S, total = streams()
    cnn = [k for k in S if k.startswith("cnn@")]
    jobs = [("real", k, sc, v) for sc in SCEN for k in cnn for v in (1, 2)]
    jobs += [("real", k, "base", v) for k in S if k.startswith("saccade") for v in (1, 2)]
    jobs += [("poisson", k, "base", v) for k in cnn for v in (1, 2)]
    with ProcessPoolExecutor(2) as ex:
        rows = list(ex.map(cell, jobs, chunksize=8))
    usable = []
    for kind in ("real", "poisson"):
        for sc in SCEN:
            for v in (1, 2):
                R = sorted((r for r in rows if r["stream"] == kind and r["scenario"] == sc and r["votes"] == v
                            and r["source"].startswith("cnn")), key=lambda r: r["fa_per_h"])
                if not R:
                    continue
                ok = None  # highest rate before precision first drops below 0.9
                for r in R:
                    if (r["precision"] or 0) < 0.9:
                        break
                    ok = r
                usable.append({"stream": kind, "scenario": sc, "votes": v,
                               "usable_up_to_fa_per_h": ok and ok["fa_per_h"],
                               "next_rate_tested": next((r["fa_per_h"] for r in R if not ok or r["fa_per_h"] > ok["fa_per_h"]), None),
                               "best_precision": max((r["precision"] or 0) for r in R),
                               "correct_per_dream_there": ok and ok["correct"]})
                print(usable[-1])
    for r in rows:
        if r["scenario"] == "base":
            print({k: (round(x, 4) if isinstance(x, float) else x) for k, x in r.items()})
    (OUT / "a5_replay.json").write_text(json.dumps(
        {"label": "EXPLORATORY, SIMULATED, added after the registered analysis, 2026-12-22", "n_dreams": N,
         "base": BASE.__dict__, "usable_rule": "precision of committed answers at least 0.9", "usable": usable,
         "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
