"""Requirement curve: what false-alarm rate and sensitivity a detector needs.
Simulated only. Grid of detector false-alarm rate x sensitivity, 8-option menu,
Zipf prior (as in Fig. 3), with and without asking each answer twice.
Writes results/requirement_curve.json and paper/figures/fig4_requirement.{png,pdf}.
Usage: python -E -P scripts/run_requirement_curve.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dreamchannel.session import SessionParams, evaluate_sessions  # noqa: E402
from dreamchannel.sim import zipf_prior  # noqa: E402

MENU, N, SEED = 8, 3000, 5
FA = [0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100]
SENS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
POLICIES = {"fixed_count": "Plain menu", "fixed_count_x2": "Ask twice"}
TARGET = 0.9


def run():
    rows = []
    for pol in POLICIES:
        for fa in FA:
            for s in SENS:
                r = evaluate_sessions(pol, MENU, SessionParams(fa_per_h=fa, sens=s),
                                      prior=zipf_prior(MENU), n_lucid=N, seed=SEED)
                tot = r["correct"] + r["total_wrong"]
                r["precision"] = r["correct"] / tot if tot else None
                rows.append(r)
                print(f"{pol:15} fa {fa:6.2f} sens {s:.1f} correct {r['correct']:.3f} "
                      f"prec {r['precision']}", flush=True)
    return rows


def summarise(rows):
    """Per policy and sensitivity: the largest grid false-alarm rate with precision >= TARGET."""
    out = {}
    for pol in POLICIES:
        out[pol] = []
        for s in SENS:
            ok = [r for r in rows if r["policy"] == pol and r["sens"] == s
                  and r["precision"] is not None and r["precision"] >= TARGET]
            best = max(ok, key=lambda r: r["fa_per_h"]) if ok else None
            out[pol].append({"sens": s, "max_fa_per_h": best["fa_per_h"] if best else None,
                             "correct_per_lucid": round(best["correct"], 3) if best else None,
                             "precision": round(best["precision"], 3) if best else None})
    return out


def figure(rows):
    """Ask twice only. Shading: precision; blue: precision 0.9.
    Cells with no committed answer are drawn as precision 0."""
    plain = FuncFormatter(lambda v, _: f"{v:g}")
    P = np.zeros((len(SENS), len(FA)))
    for r in rows:
        if r["policy"] == "fixed_count_x2":
            k = SENS.index(r["sens"]), FA.index(r["fa_per_h"])
            P[k] = r["precision"] or 0.0
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    cs = ax.contourf(FA, SENS, P, levels=[0, 0.5, 0.7, 0.8, 0.9, 1.0001], cmap="Greys")
    ax.contour(FA, SENS, P, levels=[TARGET], colors="#257de0", linewidths=2.2)
    ax.axvline(0.46, color="#f47230", lw=1.6, ls="--")
    ax.text(0.42, 0.13, "CNN, 0.46/h\n(real sensitivity\nunknown)", fontsize=7, color="#f47230",
            ha="right", va="bottom", bbox=dict(fc="white", ec="none", alpha=0.85, pad=1))
    ax.axvspan(1.18, 3.59, color="#f47230", alpha=0.18, lw=0)
    ax.text(2.06, 0.13, "CNN, later data\n1.2–3.6/h", fontsize=7, color="#f47230",
            ha="center", va="bottom", bbox=dict(fc="white", ec="none", alpha=0.85, pad=1))
    ax.axvspan(13.6, 34.8, color="#f47230", alpha=0.25, lw=0)
    ax.text(21, 0.97, "saccade chain\n13.6–34.8/h", fontsize=7, color="#f47230",
            ha="center", va="top")
    ax.annotate("template\n92–140/h", xy=(100, 0.25), xytext=(60, 0.25), fontsize=7,
                color="#f47230", ha="right", va="center",
                arrowprops=dict(arrowstyle="->", color="#f47230"))
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(plain)
    ax.set_xlim(FA[0], FA[-1])
    ax.set_ylim(0.1, 1.0)
    ax.set_xlabel("Detector false alarms per hour of REM (log scale)")
    ax.set_ylabel("Detector sensitivity to real signals")
    cb = fig.colorbar(cs, ax=ax, pad=0.02)
    cb.set_label("Precision of committed answers")
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / "paper/figures" / f"fig4_requirement.{ext}", dpi=200,
                    bbox_inches="tight")


REF_FA = [0.46, 1, 2, 3, 5]
REF_SENS = [0.2, 0.3, 0.4, 0.46, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
REF_N = 10000


def refine():
    """Ask twice only, near the boundary, with more simulated lucid dreams per cell."""
    out = []
    for fa in REF_FA:
        for s in REF_SENS:
            r = evaluate_sessions("fixed_count_x2", MENU, SessionParams(fa_per_h=fa, sens=s),
                                  prior=zipf_prior(MENU), n_lucid=REF_N, seed=SEED + 1)
            tot = r["correct"] + r["total_wrong"]
            r["precision"] = r["correct"] / tot if tot else None
            r["n_correct"] = round(r["correct"] * REF_N)
            out.append(r)
            print(f"refine fa {fa:5.2f} sens {s:.2f} correct {r['correct']:.4f} "
                  f"n_correct {r['n_correct']} prec {r['precision']}", flush=True)
    return out


def main():
    if "--figure-only" in sys.argv:
        figure(json.loads((ROOT / "results/requirement_curve.json").read_text())["rows"])
        return
    rows = run()
    summary = summarise(rows)
    refined = refine()
    (ROOT / "results/requirement_curve.json").write_text(json.dumps(
        {"menu": MENU, "n_lucid": N, "seed": SEED, "target_precision": TARGET,
         "summary": summary, "rows": rows,
         "refined_ask_twice": {"n_lucid": REF_N, "seed": SEED + 1, "rows": refined}}, indent=1))
    for pol, lst in summary.items():
        print(pol)
        for x in lst:
            print("  ", x)
    figure(rows)


if __name__ == "__main__":
    main()
