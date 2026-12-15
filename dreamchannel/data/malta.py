"""University of Malta EOG Dataset 1 (Barbara, Camilleri & Camilleri, 2020,
Biomed. Signal Process. Control 57, doi 10.1016/j.bspc.2019.101738).

6 healthy adults, 300 trials each: saccade from screen centre to a random
target (within about +-23 deg), return saccade, blink. Horizontal bipolar EOG
(electrodes at the lateral canthi), 256 Hz, 0-30 Hz band, 50 Hz notch.
ControlSignal labels samples 1 = forward saccade period, 2 = return, 3 = blink.
TargetGA rows alternate forward / return targets (degrees).

Waking data, used only for saccade SHAPE and SIZE (never as a test set).
No licence is stated on the source page: cite it; ask the authors
(nathaniel.barbara@um.edu.mt) before redistributing anything derived.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import loadmat

FS_IN = 256
OUT_FS = 50
PRE_S, POST_S = 0.15, 0.45      # shape window around the velocity peak
MIN_DEG = 8.0


def _var(path):
    return [v for k, v in loadmat(path).items() if not k.startswith("__")][0]


def load_subject(d: Path):
    """(horizontal EOG uV, control labels, forward targets deg (H), return targets)."""
    e = _var(d / "EOG.mat")
    c = _var(d / "ControlSignal.mat").ravel()
    t = _var(d / "TargetGA.mat")
    return e[0].astype(float), c, t[0::2, 0], t[1::2, 0]


def forward_onsets(c):
    return np.flatnonzero(np.diff(np.r_[0, (c == 1).astype(int)]) == 1)


def subject_gain(h, c, tgt):
    """uV per degree from a straight-line fit of forward-saccade size on target."""
    amps = []
    for i in forward_onsets(c)[:len(tgt)]:
        b = h[max(0, i - 20):i].mean() if i > 20 else h[i]
        amps.append(np.median(h[i + int(0.6 * FS_IN):i + FS_IN]) - b)
    k = min(len(amps), len(tgt))
    return float(np.polyfit(tgt[:k], np.asarray(amps[:k]), 1)[0])


def extract_shapes(root: Path):
    """Normalised forward-saccade step shapes at OUT_FS (0 before, ~1 after).

    Returns (shapes [N, L], subject [N], gain_uv_per_deg {subject: g}).
    Window: PRE_S before to POST_S after the velocity peak, inside the
    forward-saccade period only. Keeps saccades with |target| >= MIN_DEG.
    """
    lp = signal.butter(2, 30, fs=FS_IN, output="sos")
    shapes, subj, gains = [], [], {}
    for d in sorted(Path(root).glob("S*")):
        h, c, ft, _ = load_subject(d)
        sid = d.name
        g = subject_gain(h, c, ft)
        gains[sid] = g
        hs = signal.sosfiltfilt(lp, h)
        v = np.gradient(hs) * FS_IN
        on = forward_onsets(c)
        for k, i in enumerate(on[:len(ft)]):
            if abs(ft[k]) < MIN_DEG:
                continue
            end = i + np.argmax(c[i:] != 1) if (c[i:] != 1).any() else len(c)
            pk = i + int(np.argmax(np.abs(v[i:end])))
            a, b = pk - int(PRE_S * FS_IN), pk + int(POST_S * FS_IN)
            if a < 0 or b > end + int(0.1 * FS_IN):
                continue
            seg = hs[a:b]
            base = seg[:int(0.08 * FS_IN)].mean()
            final = np.median(seg[-int(0.1 * FS_IN):])
            delta = final - base
            if abs(delta) < 0.5 * abs(g) * MIN_DEG:
                continue
            s = (seg - base) / delta
            if s.min() < -0.3 or s.max() > 1.6:
                continue
            s = signal.resample_poly(s, OUT_FS, FS_IN)
            shapes.append(s)
            subj.append(sid)
    L = min(len(s) for s in shapes)
    return np.array([s[:L] for s in shapes]), np.array(subj), gains


def cached_shapes(root: Path, cache: Path):
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        return z["shapes"], z["subject"], dict(zip(z["gain_ids"], z["gain_vals"]))
    sh, sj, g = extract_shapes(root)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, shapes=sh, subject=sj, gain_ids=np.array(list(g)), gain_vals=np.array(list(g.values())))
    return sh, sj, g
