"""Exploratory A5 check (2026-12-22, simulated): how much does the replay
result depend on a few nights? Asks twice, base settings. Drops the worst
nights, and resamples nights (200 draws). Writes a5_clustering_check.json.
"""
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT)]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results/revision_2026-12-22"
from dreamchannel.replay import ReplayParams, replay  # noqa: E402

P = replace(ReplayParams(), votes=2)
KEYS = ("cnn@40", "cnn@27.378", "cnn@10.364")


def run(nights, key, n):
    off, t = 0.0, []
    for x in nights:
        t += [off + a for a in x["alarms"][key]]
        off += x["rem_s"]
    r = replay(sorted(t), off, P, n, seed=2026)
    return len(t) / off * 3600, r["precision"]


def main():
    N = json.loads((OUT / "hmc_alarm_times.json").read_text())["nights"]
    g, rows = np.random.default_rng(2026), []
    for key in KEYS:
        order = sorted(N, key=lambda x: -len(x["alarms"][key]))
        row = {"source": key}
        for k in (0, 1, 5):
            fa, p = run(order[k:], key, 10000)
            row[f"without_{k}_worst_nights"] = {"fa_per_h": round(fa, 3), "precision": round(p, 3)}
        b = [run([N[i] for i in g.integers(0, len(N), len(N))], key, 4000)[1] for _ in range(200)]
        row["night_bootstrap_ci95"] = [round(float(q), 3) for q in np.percentile(b, [2.5, 97.5])]
        row["bootstrap_share_at_or_above_0.9"] = float(np.mean(np.array(b) >= 0.9))
        rows.append(row)
        print(row)
    (OUT / "a5_clustering_check.json").write_text(json.dumps(
        {"label": "EXPLORATORY, SIMULATED, added after the registered analysis, 2026-12-22", "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
