"""Parametric synthetic left-right eye signals, for TRAINING and setting
operating points only. Never report results on these as headline numbers.

A deliberate signal of n cycles is 2n alternating saccades from centre:
left, right, left, right, ..., then a return to centre. Each saccade is a
smooth step lasting 40-90 ms; fixations last 0.2-0.8 s (Konkoly 2021 and
LaBerge's work describe full-scale, roughly 1-2 Hz sweeps). The raw step
signal goes through the same band-pass as the real data before injection,
so the 0.3 Hz high-pass shapes both alike.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

FS = 50


def raw_lr(n_cycles: int, amp: float, rng: np.random.Generator, fs: int = FS):
    """Unfiltered horizontal trace (same units as amp) and its duration in s."""
    levels = []
    for _ in range(n_cycles):
        levels += [+amp, -amp]
    levels.append(0.0)  # return to centre
    x, cur = [], 0.0
    lead = int(rng.uniform(0.2, 0.5) * fs)
    x += [0.0] * lead
    for lv in levels:
        sac = max(2, int(rng.uniform(0.04, 0.09) * fs))
        t = np.linspace(-4, 4, sac)
        x += list(cur + (lv - cur) / (1 + np.exp(-t)))
        cur = lv
        dwell = int(rng.uniform(0.2, 0.8) * fs) if lv != 0.0 else lead
        x += [cur * rng.uniform(0.9, 1.0)] * dwell
    return np.asarray(x), len(x) / fs


FAMILIES = ("base", "fast", "slow", "overshoot_drift", "asymmetric",
            "via_centre", "smooth")

# Real waking saccade shapes (University of Malta EOG Dataset 1), loaded on
# first use. Kept OUT of FAMILIES so the v1 detectors' recipes are unchanged.
_REAL = {}


def set_real_shapes(shapes: np.ndarray):
    """Register normalised real saccade step shapes [N, L] at FS (0 -> ~1)."""
    _REAL["shapes"] = np.asarray(shapes, float)


def raw_real(n_cycles: int, amp: float, rng: np.random.Generator, fs: int = FS):
    """Like raw_lr, but every saccade is a randomly drawn REAL saccade shape,
    scaled to its jump. Keeps the real overshoot, rise time and early drift.
    Fixation times are not in the waking data, so they stay 0.2-0.8 s."""
    if "shapes" not in _REAL:
        raise RuntimeError("call set_real_shapes() first")
    sh = _REAL["shapes"]
    levels = []
    for _ in range(n_cycles):
        levels += [+amp, -amp]
    levels.append(0.0)
    lead = int(rng.uniform(0.2, 0.5) * fs)
    x, cur = [0.0] * lead, 0.0
    for i, lv in enumerate(levels):
        s = sh[rng.integers(len(sh))]
        x += list(cur + (lv - cur) * s)
        cur = x[-1]
        last = i == len(levels) - 1
        dwell = lead if last else max(0, int(rng.uniform(0.2, 0.8) * fs) - len(s) // 2)
        x += [cur] * dwell
    return np.asarray(x), len(x) / fs


def raw_family(family: str, n_cycles: int, amp: float, rng: np.random.Generator,
               fs: int = FS):
    """Shape families for the held-out-shape stress test. "base" is raw_lr
    unchanged. The others are plausible ways a real dreamer's signal could
    differ from it (all are assumptions; none is fitted to real data):

    fast             fixations 0.08-0.25 s, saccades 25-50 ms
    slow             fixations 0.8-1.6 s
    overshoot_drift  saccade overshoot (glissade) then exponential drift
                     back toward centre during each fixation
    asymmetric       one side 0.35-0.7x the other, plus a centre offset
    via_centre       L, centre, R, centre, ... (pauses at centre)
    smooth           sinusoidal sweeps at 0.6-1.5 Hz, no saccade steps
    """
    if family == "base":
        return raw_lr(n_cycles, amp, rng, fs)
    if family == "real":
        return raw_real(n_cycles, amp, rng, fs)
    lead = int(rng.uniform(0.2, 0.5) * fs)
    if family == "smooth":
        f = rng.uniform(0.6, 1.5)
        t = np.arange(int(n_cycles / f * fs)) / fs
        x = np.r_[np.zeros(lead), amp * np.sin(2 * np.pi * f * t), np.zeros(lead)]
        return x, len(x) / fs
    side = [+amp, -amp]
    if family == "asymmetric":
        k = rng.uniform(0.35, 0.7)
        side = [+amp, -amp * k] if rng.random() < 0.5 else [+amp * k, -amp]
        off = rng.uniform(-0.2, 0.2) * amp
        side = [v + off for v in side]
    levels = []
    for _ in range(n_cycles):
        if family == "via_centre":
            levels += [side[0], 0.0, side[1], 0.0]
        else:
            levels += side
    if levels[-1] != 0.0:
        levels.append(0.0)
    sac_rng = (0.025, 0.05) if family == "fast" else (0.04, 0.09)
    dwell_rng = {"fast": (0.08, 0.25), "slow": (0.8, 1.6)}.get(family, (0.2, 0.8))
    x, cur = [0.0] * lead, 0.0
    for i, lv in enumerate(levels):
        sac = max(2, int(rng.uniform(*sac_rng) * fs))
        t = np.linspace(-4, 4, sac)
        step = cur + (lv - cur) / (1 + np.exp(-t))
        x += list(step)
        last = i == len(levels) - 1
        dwell = lead if last else int(rng.uniform(*dwell_rng) * fs)
        if family == "overshoot_drift" and not last:
            tt = np.arange(dwell) / fs
            over = 0.15 * (lv - cur) * np.exp(-tt / 0.03)  # glissade
            tau = rng.uniform(0.3, 1.0)
            drift = lv * (0.6 + 0.4 * np.exp(-tt / tau))   # leaks to centre
            x += list(drift + over)
        else:
            x += [lv * rng.uniform(0.9, 1.0)] * dwell
        cur = x[-1]
    return np.asarray(x), len(x) / fs


def bandpass(x: np.ndarray, fs: int = FS, band=(0.3, 15.0),
             causal: bool = False) -> np.ndarray:
    sos = signal.butter(2, band, btype="band", fs=fs, output="sos")
    return signal.sosfilt(sos, x) if causal else signal.sosfiltfilt(sos, x)


def inject(bg: np.ndarray, rng: np.random.Generator, amp: float,
           n_cycles: int, clip_at: float | None = None, fs: int = FS,
           family: str = "base", causal: bool = False):
    """Add one filtered synthetic signal to a copy of bg at a random spot.

    Returns (trace, onset_s, offset_s). If clip_at is set, the summed trace is
    clipped there (mimicking a recording ceiling) before band-pass, as in real
    data, where clipping happens at the amplifier.
    """
    s, dur = raw_family(family, n_cycles, amp, rng, fs)
    pad = int(2 * fs)
    if len(bg) < len(s) + 2 * pad:
        raise ValueError("background too short")
    start = int(rng.integers(pad, len(bg) - len(s) - pad))
    y = bg.copy()
    add = np.zeros_like(bg)
    add[start:start + len(s)] = s
    if clip_at is not None:
        add = np.clip(add, -clip_at, clip_at)
    y = y + bandpass(add, fs, causal=causal)
    return y, start / fs, (start + len(s)) / fs
