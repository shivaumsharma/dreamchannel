"""Sweep the whole-session model: detector false-alarm rate x handshake x
policy x detector sensitivity. Writes results/session_sweep.json.

False-alarm rates are the HMC benchmark's operating points (real REM). The
in-dream sensitivity is unknown until TWC_USA is scored, so it is swept.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dreamchannel.session import SessionParams, evaluate_sessions  # noqa: E402
from dreamchannel.sim import zipf_prior  # noqa: E402

FA = {"cnn_90": 0.46, "chain_70": 6.9, "chain_90": 34.8}
HANDSHAKES = {"none": (0, 0), "echo3x2": (3, 2), "echo4x1": (4, 1)}
SENS = (0.6, 0.8, 0.95)
MENU = 8
N = 4000


def main():
    rows = []
    prior = zipf_prior(MENU)
    for fa_name, fa in FA.items():
        for hs_name, (m, r) in HANDSHAKES.items():
            for sens in SENS:
                for pol in ("fixed_count", "fixed_count_x2", "bayes_split"):
                    sp = SessionParams(fa_per_h=fa, sens=sens, handshake_m=m,
                                       handshake_retries=r)
                    res = evaluate_sessions(pol, MENU, sp, prior=prior, n_lucid=N, seed=1)
                    res.update({"detector": fa_name, "handshake": hs_name})
                    res["precision"] = (res["correct"] / (res["correct"] + res["total_wrong"])
                                        if res["correct"] + res["total_wrong"] else None)
                    rows.append(res)
    out = ROOT / "results" / "session_sweep.json"
    out.write_text(json.dumps({"menu": MENU, "n_lucid": N, "fa_rates": FA, "rows": rows}, indent=1))
    print(f"{'det':9} {'hs':8} {'sens':>4} {'policy':15} {'correct':>7} {'wrong':>6} "
          f"{'falseSess':>9} {'falseWrong':>10} {'prec':>5}")
    for r in rows:
        print(f"{r['detector']:9} {r['handshake']:8} {r['sens']:>4} {r['policy']:15} "
              f"{r['correct']:7.3f} {r['wrong']:6.3f} {r['false_sessions']:9.3f} "
              f"{r['false_wrong']:10.3f} {r['precision'] or 0:5.2f}")


if __name__ == "__main__":
    main()
