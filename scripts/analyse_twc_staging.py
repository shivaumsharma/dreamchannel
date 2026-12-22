"""Exploratory, not registered: how much of the registered answer and control
windows fell in YASA-staged wake. Reads results/twc_hypnograms.json (from
scripts/stage_twc.py) and the prompt times; runs no detector.

Windows are the registered ones (dreamchannel/prompt_check.py), on recordings
with the last END_TRIM_S seconds dropped, as in the corrected run.
Validity check: the stage YASA gives the epoch at each prompt onset. Prompts
were given in REM (Konkoly et al., 2021), so a valid stager should call most
of them REM.
Writes results/twc_staging.json.
"""
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dreamchannel.data.edf import read_edf  # noqa: E402
from dreamchannel.data.twc import MATH_CODES, status_onsets  # noqa: E402
from dreamchannel.prompt_check import answer_windows, control_windows  # noqa: E402

END_TRIM_S = 2.0
STAGES = ["WAKE", "N1", "N2", "N3", "REM"]


def stage_time(stages, epoch_s, a, b):
    """Seconds of [a, b) in each stage."""
    out = Counter()
    for i, s in enumerate(stages):
        lo, hi = max(a, i * epoch_s), min(b, (i + 1) * epoch_s)
        if hi > lo:
            out[s] += hi - lo
    return out


def main():
    hyp = json.loads((ROOT / "results/twc_hypnograms.json").read_text())
    ep = hyp["epoch_s"]
    z = zipfile.ZipFile(ROOT / "data/raw/TWC_USA/inner/TWC_USA.zip")
    tot = {"answer": Counter(), "control": Counter()}
    onset = Counter()
    per_case = []
    for case, h in hyp["cases"].items():
        with z.open(f"Data/PSG/{case}.edf") as f:
            e = read_edf(f, want=["Status"])
        fs = e.fs[0]
        prompts = [i / fs for i, c in status_onsets(e.channel("Status"), fs) if c in MATH_CODES]
        dur = h["dur_s"] - END_TRIM_S
        prompts = [t for t in prompts if t < dur]
        aw, cw = answer_windows(prompts, dur), control_windows(prompts, dur)
        row = {"case": case, "n_prompts": len(prompts)}
        for kind, wins in (("answer", aw), ("control", cw)):
            c = Counter()
            for a, b in wins:
                c.update(stage_time(h["stages"], ep, a, b))
            tot[kind].update(c)
            row[kind] = {s: round(c[s], 1) for s in STAGES}
        on = Counter(h["stages"][min(int(t // ep), len(h["stages"]) - 1)] for t in prompts)
        onset.update(on)
        row["prompt_onset_stage"] = dict(on)
        per_case.append(row)

    def frac(c):
        n = sum(c.values())
        return {s: round(c[s] / n, 3) for s in STAGES} | {"total_min": round(n / 60, 1)}

    n_on = sum(onset.values())
    out = {"note": "Exploratory, not registered. YASA staging, no detector run.",
           "answer_windows": frac(tot["answer"]), "control_windows": frac(tot["control"]),
           "prompt_onset_stage": {s: onset[s] for s in STAGES},
           "prompt_onset_rem_share": round(onset["REM"] / n_on, 3),
           "per_case": per_case}
    (ROOT / "results/twc_staging.json").write_text(json.dumps(out, indent=1))
    for k in ("answer_windows", "control_windows", "prompt_onset_stage", "prompt_onset_rem_share"):
        print(k, out[k])


if __name__ == "__main__":
    main()
