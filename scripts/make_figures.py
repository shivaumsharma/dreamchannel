"""Paper figures. Writes paper/figures/fig1_false_alarms.{png,pdf} and
fig2_session_tradeoff.{png,pdf}.

Fig 1 is read straight from results/fa_benchmark_hmc.json, audit_fa_hmc.json
(night-level bootstrap CIs) and fa_sleepedf.json. Nothing is recomputed.
Fig 2 runs the session simulator over a grid of detector false-alarm rates
and caches the rows in results/fig2_sweep.json. It is simulated, and the figure
says so.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

PLAIN = FuncFormatter(lambda v, _: f"{v:g}")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dreamchannel.session import SessionParams, evaluate_sessions  # noqa: E402
from dreamchannel.sim import zipf_prior  # noqa: E402

OUT = ROOT / "paper" / "figures"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
})

DETS = [("cnn", "Small CNN (primary)"), ("cnn_all", "CNN, all shapes (secondary)"),
        ("saccade_chain", "Saccade chain"), ("template", "Template match")]


def load(name):
    return json.loads((ROOT / "results" / name).read_text())


def fig1():
    audit = {r["detector"]: r for r in load("audit_fa_hmc.json")["rows"] if r["target"] == 0.9}
    bench = {r["detector"]: r for r in load("fa_benchmark_hmc.json")["results"]
             if r["synthetic_sens_target"] == 0.9}
    sedf = {r["detector"]: r for r in load("fa_sleepedf.json")["rows"] if r["target"] == 0.9}

    fig, ax = plt.subplots(figsize=(6.0, 2.9))
    y = np.arange(len(DETS))[::-1]
    off = 0.14
    for i, (key, _) in enumerate(DETS):
        sets = [
            ("HMC, clinical (8 test nights, 10.9 h REM)", BLUE, +off,
             bench[key]["fa_per_hour"], audit[key]["rem_fa_night_boot_ci95"]),
            ("Sleep-EDF, healthy 25–34 y (20 nights, 31.2 h REM)", ORANGE, -off,
             sedf[key]["rem_fa_per_h"], sedf[key]["rem_night_boot_ci95"]),
        ]
        for label, col, dy, v, ci in sets:
            lo, hi = max(ci[0], 0.05), ci[1]
            ax.plot([lo, hi], [y[i] + dy] * 2, color=col, lw=2, solid_capstyle="round")
            ax.plot(v, y[i] + dy, "o", ms=6, color=col, mec="white", mew=1.2,
                    label=label if i == 0 else None, zorder=3)
            ax.text(hi * 1.15, y[i] + dy, f"{v:.2f}" if v < 10 else f"{v:.0f}",
                    va="center", fontsize=8, color=INK)
    ax.axvline(1.0, color=INK2, lw=1, ls=(0, (3, 3)))
    ax.text(1.05, len(DETS) - 0.45, "1 false alarm/h", fontsize=8, color=INK2, va="top")
    ax.set_xscale("log")
    ax.set_xlim(0.08, 400)
    ax.set_ylim(-0.6, len(DETS) - 0.4)
    ax.set_yticks(y, [d[1] for d in DETS])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("False alarms per hour of real REM sleep (log scale)")
    ax.xaxis.set_major_formatter(PLAIN)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=1, fontsize=7.5)
    ax.set_title("Fig. 1  False alarms on real REM at the 90% synthetic-sensitivity threshold\n"
                 "dot = rate, bar = night-level bootstrap 95% CI (lower ends below 0.05 drawn at 0.05)",
                 fontsize=8.5, loc="left", color=INK)
    save(fig, "fig1_false_alarms")


POLICIES = [("none", "fixed_count", 0, 0, "No safeguard", ORANGE),
            ("x2", "fixed_count_x2", 0, 0, "Ask each answer twice", BLUE),
            ("echo", "fixed_count", 3, 2, "Echo handshake (3 beeps, 2 tries)", AQUA)]
FA_GRID = [0.1, 0.2, 0.46, 1, 2, 5, 10, 20, 34.8]


def sweep(n=3000):
    cache = ROOT / "results" / "fig2_sweep.json"
    if cache.exists():
        return json.loads(cache.read_text())
    prior = zipf_prior(8)
    rows = []
    for key, pol, m, r, *_ in POLICIES:
        for fa in FA_GRID:
            sp = SessionParams(fa_per_h=fa, sens=0.8, handshake_m=m, handshake_retries=r)
            res = evaluate_sessions(pol, 8, sp, prior=prior, n_lucid=n, seed=1)
            res["key"] = key
            rows.append(res)
            print(key, fa, round(res["correct"], 3), round(res["total_wrong"], 3))
    out = {"n_lucid": n, "sens": 0.8, "menu": 8, "rows": rows}
    cache.write_text(json.dumps(out, indent=1))
    return out


def fig2():
    data = sweep()
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.8), sharex=True)
    for key, _, _, _, label, col in POLICIES:
        rs = sorted((r for r in data["rows"] if r["key"] == key), key=lambda r: r["fa_per_h"])
        fa = [r["fa_per_h"] for r in rs]
        a.plot(fa, [max(r["total_wrong"], 1e-3) for r in rs], "-o", color=col, lw=2, ms=4,
               mec="white", mew=0.8, label=label)
        b.plot(fa, [r["correct"] for r in rs], "-o", color=col, lw=2, ms=4,
               mec="white", mew=0.8, label=label)
    for ax in (a, b):
        ax.set_xscale("log")
        for v, name in ((0.46, "CNN"), (34.8, "chain")):
            ax.axvline(v, color=INK2, lw=0.8, ls=(0, (2, 3)))
            ax.text(v * 1.08, 0.98, name, transform=ax.get_xaxis_transform(),
                    fontsize=7.5, color=INK2, va="top")
        ax.xaxis.set_major_formatter(PLAIN)
        ax.set_xlabel("Detector false alarms per hour of REM (log)")
    a.set_yscale("log")
    a.yaxis.set_major_formatter(PLAIN)
    a.set_ylabel("Wrong commits per lucid dream")
    a.axhline(1, color=INK2, lw=0.6)
    b.set_ylabel("Correct commits per lucid dream")
    b.set_ylim(0, None)
    a.set_title("(a) Wrong answers", fontsize=9, loc="left")
    b.set_title("(b) Correct answers", fontsize=9, loc="left")
    h, lab = a.get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=7.5, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle("Fig. 2  SIMULATED whole nights (not measured): detector sensitivity 0.8, 8-option menu,\n"
                 f"{data['n_lucid']:,} lucid dreams per point. Dotted lines: measured HMC rates of the CNN and saccade chain.",
                 fontsize=8.5, x=0.01, y=1.06, ha="left", color=INK)
    save(fig, "fig2_session_tradeoff")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


if __name__ == "__main__":
    fig1()
    fig2()
