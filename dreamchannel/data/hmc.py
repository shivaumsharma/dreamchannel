"""HMC sleep staging dataset (PhysioNet hmc-sleep-staging 1.1, CC BY 4.0).

Clinical referrals (mean age 54, mixed sleep disorders), 256 Hz. The
horizontal eye trace is E1-M2 minus E2-M2, per the dataset notes. Sleep
stages come from technicians' 30 s scoring in SNxxx_sleepscoring.txt.
These nights contain no deliberate signals, so all REM here is negative.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy import signal

from .edf import read_edf

OUT_FS = 50
MIN_RUN_S = 60.0


def rem_intervals(scoring_txt: Path):
    """[(start_s, end_s)] of epochs scored 'Sleep stage R', merged."""
    with open(scoring_txt, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    head = [h.strip().lower() for h in rows[0]]
    i_on = next(i for i, h in enumerate(head) if "onset" in h)
    i_dur = next(i for i, h in enumerate(head) if "duration" in h)
    i_ann = next(i for i, h in enumerate(head) if "annotation" in h)
    iv = []
    for r in rows[1:]:
        if len(r) <= i_ann or r[i_ann].strip() != "Sleep stage R":
            continue
        a = float(r[i_on]); b = a + float(r[i_dur])
        if iv and abs(iv[-1][1] - a) < 1e-6:
            iv[-1][1] = b
        else:
            iv.append([a, b])
    return [(a, b) for a, b in iv]


def load_night(edf_path: Path, scoring_txt: Path, causal: bool = False):
    """Returns (heog at 50 Hz band-passed in uV, list of REM runs as slices)."""
    with open(edf_path, "rb") as f:
        e = read_edf(f, want=None)
    e1 = next(l for l in e.labels if "E1" in l)
    e2 = next(l for l in e.labels if "E2" in l)
    fs = e.fs[e.labels.index(e1)]
    x = e.channel(e1) - e.channel(e2)
    sos = signal.butter(2, (0.3, 15.0), btype="band", fs=fs, output="sos")
    x = signal.sosfilt(sos, x) if causal else signal.sosfiltfilt(sos, x)
    up, down = OUT_FS, int(fs)
    g = np.gcd(up, down)
    x = signal.resample_poly(x, up // g, down // g)
    runs = []
    for a, b in rem_intervals(scoring_txt):
        if b - a >= MIN_RUN_S:
            runs.append(slice(int(a * OUT_FS), min(int(b * OUT_FS), len(x))))
    return x, runs


STAGES = {"Sleep stage W": "W", "Sleep stage N1": "N1", "Sleep stage N2": "N2",
          "Sleep stage N3": "N3", "Sleep stage R": "R"}


def stage_epochs(scoring_txt: Path):
    """[(start_s, end_s, stage)] for every scored epoch (W, N1, N2, N3, R)."""
    with open(scoring_txt, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    head = [h.strip().lower() for h in rows[0]]
    i_on = next(i for i, h in enumerate(head) if "onset" in h)
    i_dur = next(i for i, h in enumerate(head) if "duration" in h)
    i_ann = next(i for i, h in enumerate(head) if "annotation" in h)
    out = []
    for r in rows[1:]:
        if len(r) > i_ann and r[i_ann].strip() in STAGES:
            a = float(r[i_on])
            out.append((a, a + float(r[i_dur]), STAGES[r[i_ann].strip()]))
    return out
