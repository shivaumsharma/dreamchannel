"""Figure 3: the registered TWC_USA check (corrected run, offline, 90%
synthetic-sensitivity threshold). Read straight from
results/twc_prompt_check_corrected.json; nothing is recomputed.
(a) detections per hour in answer windows vs nearby control windows;
(b) exact count matches vs the permutation-null mean.
Writes paper/figures/fig3_twc_check.{png,pdf}.
Usage: python -E -P scripts/make_fig3_twc.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures"
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "axes.axisbelow": True, "font.family": "DejaVu Sans",
})
DETS = [("cnn", "Small CNN (primary)"), ("cnn_all", "CNN, all shapes"),
        ("saccade_chain", "Saccade chain"), ("template", "Template match")]


def main():
    res = json.loads((ROOT / "results/twc_prompt_check_corrected.json").read_text())["results"]
    R = {r["detector"]: r for r in res if r["mode"] == "offline" and r["target"] == 0.9}
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1.25, 1]})
    y = list(range(len(DETS)))[::-1]
    for yi, (k, name) in zip(y, DETS):
        r = R[k]
        ans = 60 * r["answer_events"] / r["answer_minutes"]
        ctl = 60 * r["control_events"] / r["control_minutes"]
        a.plot([ctl, ans], [yi, yi], color=GRID, lw=3, zorder=1)
        a.plot(ctl, yi, "o", ms=7, color=ORANGE, mec="white", mew=1.2, zorder=2,
               label="Control windows" if yi == y[0] else None)
        a.plot(ans, yi, "o", ms=7, color=BLUE, mec="white", mew=1.2, zorder=3,
               label="Answer windows (≤ 40 s after a prompt)" if yi == y[0] else None)
        a.text(max(ans, ctl) + 4, yi, f"{ans:.0f} vs {ctl:.0f}", va="center", fontsize=7.5, color=INK)
        m, nul, p = r["arith_exact_matches"], r["arith_null_mean"], r["arith_perm_p"]
        if r["arith_events"]:
            b.plot([nul, m], [yi, yi], color=GRID, lw=3, zorder=1)
            b.plot(nul, yi, "o", ms=7, mfc="white", mec=INK2, mew=1.4, zorder=2,
                   label="Expected by chance" if k == "cnn_all" else None)
            b.plot(m, yi, "o", ms=7, color=BLUE, mec="white", mew=1.2, zorder=3,
                   label="Observed exact matches" if k == "cnn_all" else None)
            b.text(max(m, nul) + 0.8, yi, f"p = {p:.2f}", va="center", fontsize=7.5, color=INK)
        else:
            b.text(0.3, yi, "no detections", va="center", fontsize=7.5, color=INK2)
    for ax in (a, b):
        ax.set_yticks(y)
        ax.set_ylim(-0.6, len(DETS) - 0.4)
    a.set_yticklabels([n for _, n in DETS])
    b.set_yticklabels([])
    a.set_xlim(0, 150)
    b.set_xlim(0, 30)
    a.set_xlabel("Detections per hour")
    b.set_xlabel("Detections whose count equals the answer")
    a.set_title("(a) Detection rate", fontsize=9, loc="left")
    b.set_title("(b) Count matches the correct answer?", fontsize=9, loc="left")
    a.legend(loc="upper center", bbox_to_anchor=(0.45, -0.28), fontsize=7.5, frameon=False, ncol=1)
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), fontsize=7.5, frameon=False, ncol=1)
    fig.suptitle("Fig. 3  Registered check on real dreamers' answers (TWC_USA, corrected run, 90% threshold)",
                 fontsize=8.5, x=0.01, y=1.04, ha="left", color=INK)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig3_twc_check.{ext}", dpi=200, bbox_inches="tight")
    print("wrote", OUT / "fig3_twc_check.png")


if __name__ == "__main__":
    main()
