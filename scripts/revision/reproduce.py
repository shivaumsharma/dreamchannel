"""Rerun every analysis added on 2026-12-22 into a new folder and compare it
with the committed results. Nothing existing is overwritten.

    python -E -P scripts/revision/reproduce.py results/my_rerun

Needs TWC_USA and the further HMC nights under data/raw (see README). The two
extraction steps rerun the frozen detectors and stop if any count differs from
the stored registered, corrected or HMC results. Takes about 20 minutes.
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / "results/revision_2026-12-22"
STEPS = ("extract_twc", "extract_alarms", "analyse_twc", "replay_sessions", "check_clustering", "check_prefixes")


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    out = Path(sys.argv[1]).resolve()
    if out.exists():
        sys.exit(f"{out} exists; give a new folder")
    out.mkdir(parents=True)
    for s in STEPS:
        print("==", s, flush=True)
        subprocess.run([sys.executable, "-E", "-P", str(ROOT / f"scripts/revision/{s}.py"), str(out)], check=True, cwd=ROOT)
    bad = 0
    for f in sorted(REF.glob("*.json")) + sorted(REF.glob("*.csv")):
        g = out / f.name
        read = (lambda p: json.loads(p.read_text())) if f.suffix == ".json" else (lambda p: p.read_text().splitlines())
        same = g.exists() and read(f) == read(g)
        bad += not same
        print("same     " if same else "DIFFERENT", f.name)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
