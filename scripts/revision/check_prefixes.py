"""Exploratory A6 (2026-12-22): does any real-time decision change later?
Reruns the streaming pipeline and the past-only count on growing prefixes of
each prompted TWC_USA recording (raw data cut first). A decision is issued
LAG_S after its event; every decision issued by the end of a prefix must equal
the full-recording decision. Also writes the artifact trace plot (A1).
"""
import json
import sys
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results/revision_2026-12-22"
from dreamchannel import revision as R  # noqa: E402

LAG_S = 9.0      # counter needs 8 s after the event, resampling 0.2 s, plus a margin
STEP_S = 97.0       # not a multiple of the 30 s scale update


def decide(raw, fs, dets, thr):
    from dreamchannel.detect.detectors import FS, events
    from dreamchannel.realtime import SegNorm, running_scales
    x, dur = R.prep(raw, fs, causal=True)
    sx, sv, ready = running_scales(x, np.ones(len(x), bool))
    y = np.where(ready, x / np.where(ready, sx, 1.0), 0.0)
    out = {}
    for n, d in dets.items():
        s = d.score(y, SegNorm(np.where(ready, sv, 1.0)))
        s[~ready] = -np.inf
        for tgt, t in thr[n].items():
            for e in events(s, t):
                c = R.longest(R.chains(y, e, 1.0, float(sv[int(round(e * FS))])))
                out[(n, tgt, round(e, 2))] = None if c is None else c[2] // 2
    return out, dur


def main():
    import torch
    R.low_priority(); torch.set_num_threads(2)
    import score_twc_prompts as S
    thr = json.loads((ROOT / "results/realtime_benchmark.json").read_text())["thresholds"]
    dets = S.realtime_dets()
    z = zipfile.ZipFile(ROOT / "data/raw/TWC_USA/inner/TWC_USA.zip")
    checked = 0
    diff = []
    for m in sorted(n for n in z.namelist() if n.startswith("Data/PSG/") and n.endswith(".edf")):
        raw, fs, prompts, _ = R.load_raw(z, m)
        if not prompts:
            continue
        raw = raw[: len(raw) - int(2 * fs)]
        full, dur = decide(raw, fs, dets, thr)
        for end in np.arange(180.0, dur, STEP_S):
            part, _ = decide(raw[: int(end * fs)], fs, dets, thr)
            lim = end - LAG_S
            a = {k: v for k, v in full.items() if k[2] <= lim}
            b = {k: v for k, v in part.items() if k[2] <= lim}
            checked += len(a)
            diff += [(Path(m).stem, end, *k, a.get(k, "absent"), b.get(k, "absent"))
                     for k in set(a) | set(b) if a.get(k, "absent") != b.get(k, "absent")]
        print("done", m, len(diff), flush=True)
    (OUT / "a6_prefix_check.json").write_text(json.dumps(
        {"label": "EXPLORATORY, added after the registered analysis, 2026-12-22", "decision_lag_s": LAG_S,
         "prefix_step_s": STEP_S, "decisions_compared": checked, "decisions_changed": len(diff),
         "changes": diff}, indent=1))
    print("decisions compared", checked, "changed", len(diff), diff[:8])


def plot():
    D = json.loads((OUT / "twc_extract.json").read_text())
    c = next(c for c in D["cases"] if any(e["det"] == "cnn" for e in c["v"]["registered|offline"]["events"]))
    z = zipfile.ZipFile(ROOT / "data/raw/TWC_USA/inner/TWC_USA.zip")
    raw, fs, _, _ = R.load_raw(z, f"Data/PSG/{c['case']}.edf")
    end = len(raw) / fs
    fig, ax = plt.subplots(3, 1, figsize=(7, 5), sharex=True)
    ax[0].plot(np.arange(len(raw)) / fs - end, raw / 1000, lw=.8, color="#1f1f1f")
    ax[0].set_ylabel("raw (mV)")
    for i, (vn, a) in enumerate((("registered", {}), ("corrected_2s_after_filter", {"post_trim_s": 2.0}))):
        x, _ = R.prep(raw, fs, **a)
        ax[1].plot(np.arange(len(x)) / 50 - end, x, lw=1.6 - .8 * i, color=("#f47230", "#257de0")[i],
                   label=("filtered, nothing cut (registered)", "filtered, then 2 s cut (correction)")[i])
    y, _ = R.prep(raw, fs, raw_trim_s=2.0)
    ax[2].plot(np.arange(len(x)) / 50 - end, x, lw=1.6, color="#257de0", label="filtered, then 2 s cut (correction)")
    ax[2].plot(np.arange(len(y)) / 50 - end, y, lw=.9, color="#1f1f1f", label="2 s cut, then filtered (raw first)")
    for e in c["v"]["registered|offline"]["events"]:
        if e["det"] == "cnn" and e["tgt"] == .9:
            for q in ax:
                q.axvline(e["t"] - end, color="#c0392b", ls=":", lw=1.2)
    lim = np.percentile(np.abs(y[-600:]), 99.5) * 2
    ax[2].set_ylim(-lim, lim)
    for q in ax[1:]:
        q.set_ylabel("filtered (µV)"); q.legend(fontsize=7, loc="upper left")
    ax[2].set_xlim(-8, .2); ax[2].set_xlabel("Seconds before the end of the file (dotted: CNN detection in the registered run)")
    fig.suptitle(f"End-of-file artifact, TWC_USA {c['case']}", fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "a1_end_artifact.png", dpi=170)


if __name__ == "__main__":
    plot()
    main()
