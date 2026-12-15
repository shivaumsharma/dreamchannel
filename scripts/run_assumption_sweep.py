"""How much do the simulator's conclusions depend on its assumptions?

Sweeps, at the measured CNN (0.46/h) and saccade-chain (6.9/h, 34.8/h)
false-alarm rates: early stop after k silent prompts; the dreamer's
response rate (Konkoly's 39% of prompts answered, scaled up and down); REM
monitored per real lucid dream; and whether dream-made signals occur.
Writes results/assumption_sweep.json.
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

MENU, N = 8, 3000
BASE = ChannelParams()


def responsive(scale):
    """Scale the share of prompts that get any response; keep the
    correct:wrong:ambiguous mix of the responses fixed."""
    resp = 1 - BASE.p_none
    k = min(scale * resp, 0.95) / resp
    return replace(BASE, p_correct=BASE.p_correct * k, p_wrong=BASE.p_wrong * k,
                   p_ambiguous=BASE.p_ambiguous * k,
                   p_none=1 - (1 - BASE.p_none) * k)


def row(label, pol, sp, params=BASE):
    r = evaluate_sessions(pol, MENU, sp, params, prior=zipf_prior(MENU), n_lucid=N, seed=2)
    tot = r["correct"] + r["total_wrong"]
    r.update({"label": label, "precision": round(r["correct"] / tot, 3) if tot else None})
    print(f"{label:42} {pol:15} correct {r['correct']:.3f} wrong {r['total_wrong']:.3f} "
          f"prec {r['precision']}")
    return r


def main():
    rows = []
    for fa in (0.46, 6.9, 34.8):
        for k in (0, 2, 3, 5):
            for pol in ("fixed_count", "fixed_count_x2"):
                rows.append(row(f"fa={fa} stop_after={k}", pol,
                                SessionParams(fa_per_h=fa, stop_after_silence=k)))
    for scale in (0.5, 1.0, 1.5, 2.0):
        for pol in ("fixed_count", "fixed_count_x2"):
            rows.append(row(f"fa=0.46 response_rate x{scale}", pol,
                            SessionParams(fa_per_h=0.46, stop_after_silence=3),
                            responsive(scale)))
    for rem in (30, 60, 120, 240):
        for fa in (0.46, 6.9):
            rows.append(row(f"fa={fa} rem_min_per_lucid={rem}", "fixed_count_x2",
                            SessionParams(fa_per_h=fa, rem_min_per_lucid=rem,
                                          stop_after_silence=3)))
    for dm in (True, False):
        rows.append(row(f"fa=0.46 dream_made={dm}", "fixed_count",
                        SessionParams(fa_per_h=0.46, dream_made=dm, stop_after_silence=3)))
    (ROOT / "results/assumption_sweep.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
