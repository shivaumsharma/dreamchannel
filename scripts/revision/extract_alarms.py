"""Exploratory (2026-12-22): real alarm times on the 134 further HMC nights,
in REM time, for the session replay. Frozen CNN at its two stored thresholds
and at other thresholds, to get real alarm streams at several rates.
Checks the counts at stored thresholds against results/fa_hmc_extra.json.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results/revision_2026-12-22"
CNN_THR = [40.0, 27.378, 20.0, 15.0, 10.364, 8.0, 6.0, 4.0, 2.0, 0.0, -3.0]


def one(sid):
    import torch
    torch.set_num_threads(2)
    from audit_fa import detectors
    from dreamchannel.data.hmc import load_night
    from dreamchannel.detect.detectors import FS, Norm, events
    d = ROOT / "data/raw/HMC_extra"
    x, runs = load_night(d / f"{sid}.edf", d / f"{sid}_sleepscoring.txt")
    norm = Norm(np.concatenate([x[r] for r in runs]))
    dets, off, al = detectors(), 0.0, {}
    for r in runs:
        s = dets["cnn"].score(x[r], norm)
        for t in CNN_THR:
            al.setdefault(f"cnn@{t:g}", []).extend(round(off + e, 2) for e in events(s, t))
        s = dets["saccade_chain"].score(x[r], norm)
        for t in (9.5, 20.675):
            al.setdefault(f"saccade_chain@{t:g}", []).extend(round(off + e, 2) for e in events(s, t))
        off += len(x[r]) / FS
    print("done", sid, flush=True)
    return {"id": sid, "rem_s": off, "alarms": al}


if __name__ == "__main__":
    from dreamchannel.revision import low_priority
    low_priority()
    ref = json.loads((ROOT / "results/fa_hmc_extra.json").read_text())
    with ProcessPoolExecutor(2) as ex:
        nights = list(ex.map(one, ref["nights"]))
    for det, tgt, key in (("cnn", .9, "cnn@10.364"), ("cnn", .7, "cnn@27.378"),
                          ("saccade_chain", .9, "saccade_chain@9.5"), ("saccade_chain", .7, "saccade_chain@20.675")):
        row = next(r for r in ref["rows"] if r["detector"] == det and r["target"] == tgt)
        got = [len(n["alarms"][key]) for n in nights]
        assert got == row["per_night"], (key, sum(got), row["rem_fa"])
        print("matches stored per-night counts:", key, sum(got))
    H = sum(n["rem_s"] for n in nights) / 3600
    print({k: round(sum(len(n["alarms"][k]) for n in nights) / H, 2) for k in nights[0]["alarms"]})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "hmc_alarm_times.json").write_text(json.dumps(
        {"label": "EXPLORATORY, added after the registered analysis, 2026-12-22",
         "rem_hours": H, "nights": nights}))
