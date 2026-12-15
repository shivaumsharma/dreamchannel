"""Sleep-EDF Expanded, sleep-cassette study (PhysioNet sleep-edfx 1.0.0,
ODC-BY). Healthy community volunteers; subjects 00-19 are aged 25-34.
Horizontal EOG at 100 Hz. Stages are R&K (W, 1, 2, 3, 4, R) from the
-Hypnogram.edf EDF+ annotations; 3 and 4 are merged into N3 here.
These nights contain no deliberate signals, so every event is negative.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from scipy import signal

from .edf import read_edf

OUT_FS = 50
MIN_RUN_S = 60.0
_TAL = re.compile(rb"\+(\d+(?:\.\d+)?)\x15(\d+(?:\.\d+)?)\x14([^\x14\x00]+)\x14")
MAP = {"W": "W", "1": "N1", "2": "N2", "3": "N3", "4": "N3", "R": "R"}


def hypnogram(path: Path):
    """[(start_s, end_s, stage)] from an EDF+ hypnogram (TAL entries)."""
    raw = Path(path).read_bytes()
    ns = int(raw[252:256].decode().strip())
    data = raw[256 * (ns + 1):]
    out = []
    for on, dur, txt in _TAL.findall(data):
        lab = txt.decode("latin-1").strip()
        if lab.startswith("Sleep stage ") and lab[-1] in MAP:
            a = float(on)
            out.append((a, a + float(dur), MAP[lab[-1]]))
    return out


def load_night(psg: Path, hyp: Path, causal: bool = False):
    """Returns (heog at 50 Hz band-passed, REM runs as slices, stage epochs).
    Same filter and rate as the HMC and TWC loaders."""
    with open(psg, "rb") as f:
        e = read_edf(f, want=None)
    lab = next(l for l in e.labels if "horizontal" in l.lower())
    fs = e.fs[e.labels.index(lab)]
    x = e.channel(lab).astype(float)
    sos = signal.butter(2, (0.3, 15.0), btype="band", fs=fs, output="sos")
    x = signal.sosfilt(sos, x) if causal else signal.sosfiltfilt(sos, x)
    g = np.gcd(OUT_FS, int(fs))
    x = signal.resample_poly(x, OUT_FS // g, int(fs) // g)
    ep = hypnogram(hyp)
    runs = []  # merge back-to-back REM epochs into runs
    for a, b, s in ep:
        if s != "R":
            continue
        if runs and abs(runs[-1][1] - a) < 1e-6:
            runs[-1][1] = b
        else:
            runs.append([a, b])
    runs = [slice(int(a * OUT_FS), min(int(b * OUT_FS), len(x)))
            for a, b in runs if b - a >= MIN_RUN_S]
    return x, runs, ep
