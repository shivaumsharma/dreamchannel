"""DISCLOSED CORRECTION to the registered TWC_USA check (score_twc_prompts.py).

Found after the registered run (2026-12-15): every TWC_USA EDF ends with about
1 s of flat signal at the file's physical limit, an artifact of the EDF
conversion that the dataset README says to disregard. The registered answer
windows could reach the end of a recording; the control windows could not
(they keep 60 s from the ends). All 8 CNN answer-window detections fell
0.5-1.0 s before the end of a file, i.e. on this artifact, and the "clipping"
flag marked the same artifact (TWC_USA has no other samples at its limits).

This script reruns the registered analysis unchanged except that the last
END_TRIM_S seconds of every recording are dropped before anything else.
The registered result (results/twc_prompt_check.json) is kept and reported
alongside. Writes results/twc_prompt_check_corrected.json.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import score_twc_prompts as S  # noqa: E402
from dreamchannel.data import twc  # noqa: E402

END_TRIM_S = 2.0
_orig = twc.load_case


def load_case_trimmed(z, member, causal=False):
    traces, clip, prompts, montage, dur = _orig(z, member, causal=causal)
    n = int((dur - END_TRIM_S) * twc.OUT_FS)
    traces = {k: v[:n] for k, v in traces.items()}
    return traces, clip[:n], prompts, montage, n / twc.OUT_FS


if __name__ == "__main__":
    out = ROOT / "results/twc_prompt_check_corrected.json"
    if out.exists():
        sys.exit("corrected result exists: run once only.")
    S.load_case = load_case_trimmed
    orig_main_path = ROOT / "results/twc_prompt_check.json"
    # main() writes to the registered path; redirect it.
    import json
    real_write = Path.write_text

    def write_redirect(self, data, *a, **k):
        if self == orig_main_path:
            return real_write(out, data, *a, **k)
        return real_write(self, data, *a, **k)
    Path.write_text = write_redirect
    S.main()
    d = json.loads(out.read_text())
    d["correction"] = {"end_trim_s": END_TRIM_S, "reason": __doc__.strip().splitlines()[0]}
    real_write(out, json.dumps(d, indent=1))
    print("wrote", out)
