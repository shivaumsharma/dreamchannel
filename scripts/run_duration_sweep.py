"""Do the simulator's conclusions depend on how long a lucid dream lasts?

The default (lognormal, mean 113 s, clipped to 25-385 s) is attributed to
Carr et al. (2020/2023), which we have not been able to read. This sweeps the
mean from 60 s to 240 s, at the measured CNN (0.46/h) and saccade-chain
(6.9/h, 34.8/h) false-alarm rates, for three safeguards. The upper clip
scales with the mean (385/113 of it, never below 385 s) so long means are not
cut off. Writes results/duration_sweep.json.
"""
import json
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dreamchannel.channel import ChannelParams  # noqa: E402
from dreamchannel.session import SessionParams, evaluate_sessions  # noqa: E402
from dreamchannel.sim import zipf_prior  # noqa: E402

MENU, N, SENS = 8, 3000, 0.8
MEANS = (60, 90, 113, 150, 200, 240)
FA = (0.46, 6.9, 34.8)
SAFEGUARDS = {"none": ("fixed_count", 0, 0), "ask_twice": ("fixed_count_x2", 0, 0),
              "echo3x2": ("fixed_count", 3, 2)}


def main():
    prior = zipf_prior(MENU)
    rows = []
    for mean in MEANS:
        params = replace(ChannelParams(), dur_mean_s=float(mean),
                         dur_max_s=max(385.0, 385.0 / 113.0 * mean))
        for fa in FA:
            for name, (pol, m, r) in SAFEGUARDS.items():
                sp = SessionParams(fa_per_h=fa, sens=SENS, handshake_m=m, handshake_retries=r)
                res = evaluate_sessions(pol, MENU, sp, params=params, prior=prior,
                                        n_lucid=N, seed=1)
                tot = res["correct"] + res["total_wrong"]
                res.update({"dur_mean_s": mean, "safeguard": name,
                            "precision": res["correct"] / tot if tot else None})
                rows.append(res)
                print(f"mean {mean:>3}s fa {fa:>5} {name:9} correct {res['correct']:.3f} "
                      f"wrong {res['total_wrong']:.3f} prec {res['precision'] or 0:.2f}",
                      flush=True)
    out = ROOT / "results" / "duration_sweep.json"
    out.write_text(json.dumps({"menu": MENU, "n_lucid": N, "sens": SENS, "rows": rows}, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
