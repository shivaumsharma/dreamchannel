"""Helpers for the exploratory analyses of 2026-12-22 (not registered).

The registered code (prompt_check.py, score_twc_prompts.py) is imported, not
changed. Everything here was added after the registered analysis.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

from .data import twc
from .data.edf import read_edf
from .detect.detectors import FS, velocity
from .prompt_check import COUNT_GAP_S, COUNT_H, COUNT_POST_S, COUNT_PRE_S, COUNT_REL

# Span of trace (s, relative to the event time) that a detector's score at the
# event time is computed from. Used to ask whether a counted chain overlaps it.
SUPPORT_S = {"cnn": (-3.5, 0.5), "cnn_all": (-3.5, 0.5),
             "template": (-2.5, 2.5), "saccade_chain": (-0.15, 0.15)}


def load_raw(z, member):
    """Raw heog (uV) as the registered loader builds it, fs, prompts."""
    with z.open(member) as f:
        e = read_edf(f, want=["Status", "R-HEOG", "L-HEOG"])
    fs = e.fs[e.labels.index("Status")]
    if {"L-HEOG", "R-HEOG"} <= set(e.labels):
        x = e.channel("L-HEOG") - e.channel("R-HEOG")
    else:
        x = e.channel("R-HEOG")
    prompts = [(i / fs, c) for i, c in twc.status_onsets(e.channel("Status"), fs)
               if c in twc.MATH_CODES]
    return x, fs, prompts, e


def prep(raw, fs, raw_trim_s=0.0, post_trim_s=0.0, causal=False):
    """(trace at 50 Hz, duration). raw_trim_s is cut before any filtering,
    post_trim_s after it (what the disclosed correction did)."""
    if raw_trim_s:
        raw = raw[: len(raw) - int(round(raw_trim_s * fs))]
    x = twc._prep(raw, fs, causal=causal)
    if post_trim_s:
        x = x[: int((len(x) / FS - post_trim_s) * FS)]
    return x, len(x) / FS


def chains(x, t_event, norm_x, norm_v, fs=FS):
    """All alternating saccade chains (2 or more saccades) in the counter's
    window, as (start_s, end_s, saccades). Same rules as count_lr."""
    a = max(0, int((t_event - COUNT_PRE_S) * fs))
    b = min(len(x), int((t_event + COUNT_POST_S) * fs))
    v = velocity(x[a:b] / norm_x) / norm_v
    h = max(COUNT_H, COUNT_REL * float(np.abs(v).max()))
    pk = []
    for sgn in (1, -1):
        idx, _ = find_peaks(sgn * v, height=h, distance=int(0.15 * fs))
        pk += [(int(i), sgn) for i in idx]
    pk.sort()
    out, cur = [], []
    for i, s in pk:
        near = cur and (i - cur[-1][0]) / fs <= COUNT_GAP_S
        if near and s != cur[-1][1]:
            cur.append((i, s))
        elif near:
            cur[-1] = (i, s)
        else:
            out.append(cur)
            cur = [(i, s)]
    out.append(cur)
    return [((a + c[0][0]) / fs, (a + c[-1][0]) / fs, len(c)) for c in out if len(c) >= 2]


def longest(chs):
    """First longest chain, as count_lr picks it, or None."""
    return max(chs, key=lambda c: c[2]) if chs else None


def overlapping(chs, t_event, detector):
    lo, hi = SUPPORT_S[detector]
    return [c for c in chs if c[0] <= t_event + hi and c[1] >= t_event + lo]


def low_priority():
    """Run this process and its workers below normal priority (Windows/POSIX)."""
    import os
    import sys
    if sys.platform == "win32":
        import ctypes
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x4000)
    else:
        os.nice(10)
