"""Two simulator assumptions flagged in review (v1.1 of the paper):
1. Correlated misperceptions: a misperceived answer is repeated on the next
   prompt with probability rho (the ask-twice safeguard assumes rho = 0).
2. Live-staging error: wake time per lucid dream taken for REM, during which
   the detector false-alarms at its measured wake rate (HMC/Sleep-EDF wake,
   whole-recording normalisation: CNN 6.1-8.6/h; saccade chain 86/h).
Simulated only. Writes results/v11_sweeps.json.
Usage: python -E -P scripts/run_v11_sweeps.py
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

MENU, N = 8, 4000


def row(label, pol, sp, params=ChannelParams()):
    r = evaluate_sessions(pol, MENU, sp, params, prior=zipf_prior(MENU), n_lucid=N, seed=3)
    tot = r["correct"] + r["total_wrong"]
    r.update({"label": label, "precision": round(r["correct"] / tot, 3) if tot else None})
    print(f"{label:40} {pol:15} correct {r['correct']:.3f} wrong {r['total_wrong']:.3f} "
          f"false_sess {r['false_sessions']:.2f} prec {r['precision']}", flush=True)
    return r


def main():
    rows = []
    for rho in (0.0, 0.25, 0.5, 0.75, 1.0):
        for pol in ("fixed_count", "fixed_count_x2"):
            rows.append(row(f"cnn 0.46/h rho={rho}", pol, SessionParams(fa_per_h=0.46),
                            ChannelParams(p_false_repeat=rho)))
    for wake in (0, 5, 15, 30, 60):
        for fa_w in (6.1, 8.6):
            for pol in ("fixed_count", "fixed_count_x2"):
                rows.append(row(f"cnn 0.46/h wake={wake}min fa_wake={fa_w}", pol,
                                SessionParams(fa_per_h=0.46, wake_min_per_lucid=wake,
                                              fa_wake_per_h=fa_w)))
    for wake in (0, 15, 60):
        rows.append(row(f"chain 34.8/h wake={wake}min fa_wake=86", "fixed_count_x2",
                        SessionParams(fa_per_h=34.8, wake_min_per_lucid=wake, fa_wake_per_h=86)))
    (ROOT / "results/v11_sweeps.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
