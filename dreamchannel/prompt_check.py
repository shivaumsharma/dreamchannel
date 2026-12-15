"""Label-free check of detector sensitivity on TWC_USA (replaces hand labels).

TWC_USA marks every math prompt in its Status channel (codes 1-20), and the
dataset's ExperimentalDescription.txt gives the problem behind each code, so
the correct answer (a number of left-right eye movements) is known for every
prompt. Two checks follow, neither needing a human label:

1. Prompt-locked detection. Detections per minute inside answer windows
   (from a prompt to ANSWER_S after it, merged across bursts of prompts)
   against control windows far from any prompt. The excess estimates how
   many real responses each detector finds.
2. Arithmetic agreement. Each detection inside an answer window is given
   to the most recent prompt. Its left-right count, read by a fixed counter,
   is compared with that prompt's correct answer. A permutation test
   (answers shuffled across prompts) says whether matches beat chance.

Everything here is fixed before it is run on TWC_USA. The counter's settings
were checked on synthetic signals only (tests/test_prompt_check.py).
"""
from __future__ import annotations

import numpy as np

from .detect.detectors import FS, velocity

ANSWER_S = 40.0          # answer window after a prompt (same as the frozen rules)
CONTROL_CLEAR_S = 60.0   # control windows start/end at least this far from a prompt
CONTROL_LEN_S = 40.0
CONTROL_NEAR_S = 300.0   # ...but within this of some prompt, so controls sit in the
                         # same sleep period as answers (TWC_USA has no staging)

# Correct answers by Status code, from ExperimentalDescription.txt (TWC_USA).
_EARLY = {1: "9-7", 2: "3+2", 3: "14-13", 4: "6+1", 5: "19-16", 6: "1+1", 7: "5-2",
          8: "1+4", 9: "15-10", 10: "3+3", 11: "8-4", 12: "2+2", 13: "8-0", 14: "4+1",
          15: "14-13", 16: "2+4", 17: "16-13", 18: "3+1", 19: "10-8", 20: "1+0"}
_LATE = {1: "9-7", 2: "3+1", 3: "8-7", 4: "1+2", 5: "9-6", 6: "1+1", 7: "5-2", 8: "4-1",
         9: "8-6", 10: "8-5", 11: "2+2", 12: "2+1", 13: "3+0", 14: "1+0", 15: "7-4",
         16: "2+0", 17: "6-3", 18: "3-1", 19: "5-4", 20: "1+0"}


def _eval(expr: str) -> int:
    a, op, b = (expr.partition("+") if "+" in expr else expr.partition("-"))
    return int(a) + int(b) if op == "+" else int(a) - int(b)


def correct_answer(case_no: int, code: int) -> int:
    """Correct LR count for a prompt code; the key changed after case 08."""
    return _eval((_EARLY if case_no <= 8 else _LATE)[code])


def answer_windows(prompt_times, dur_s):
    """Merged [start, end) spans from each prompt to ANSWER_S after it."""
    out = []
    for t in sorted(prompt_times):
        a, b = t, min(dur_s, t + ANSWER_S)
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def control_windows(prompt_times, dur_s):
    """Non-overlapping CONTROL_LEN_S windows at least CONTROL_CLEAR_S from
    every prompt (before and after), and from the recording's ends, and
    within CONTROL_NEAR_S of the nearest prompt."""
    pts = np.sort(np.asarray(prompt_times, float))
    out, t = [], CONTROL_CLEAR_S
    while t + CONTROL_LEN_S <= dur_s - CONTROL_CLEAR_S:
        a, b = t, t + CONTROL_LEN_S
        near = pts[(pts > a - CONTROL_CLEAR_S - ANSWER_S) & (pts < b + CONTROL_CLEAR_S)]
        if len(near) == 0:
            if len(pts) and np.min(np.abs(pts - (a + b) / 2)) <= CONTROL_NEAR_S:
                out.append((a, b))
            t = b
        else:
            t = float(near.max()) + ANSWER_S + CONTROL_CLEAR_S
    return out


def owning_prompt(t_event, prompts):
    """(time, code) of the latest prompt at or before t_event within ANSWER_S."""
    best = None
    for pt, code in prompts:
        if pt <= t_event <= pt + ANSWER_S and (best is None or pt > best[0]):
            best = (pt, code)
    return best


# --- left-right counter -----------------------------------------------------
COUNT_H = 4.0            # minimum velocity peak height, robust units
COUNT_REL = 0.4          # ...and at least this share of the largest peak nearby
COUNT_GAP_S = 1.5        # max gap between saccades in one signal
COUNT_PRE_S, COUNT_POST_S = 6.0, 8.0   # span searched around a detection


def count_lr(x: np.ndarray, t_event: float, norm, fs: int = FS):
    """Number of full left-right movements in the signal around t_event.

    Finds velocity peaks above COUNT_H and above COUNT_REL x the largest
    peak in the span, that alternate in sign with gaps of at
    most COUNT_GAP_S, takes the longest such chain that covers or lies near
    t_event, and returns saccades // 2 (LRLR from centre is 4-5 saccades).
    Returns None if no chain of 2 or more saccades is found.
    """
    from scipy.signal import find_peaks
    a = max(0, int((t_event - COUNT_PRE_S) * fs))
    b = min(len(x), int((t_event + COUNT_POST_S) * fs))
    v = velocity(x[a:b] / norm.x) / norm.v
    h = max(COUNT_H, COUNT_REL * float(np.abs(v).max()))
    pk = []
    for sgn in (1, -1):
        idx, _ = find_peaks(sgn * v, height=h, distance=int(0.15 * fs))
        pk += [(i, sgn) for i in idx]
    pk.sort()
    best, cur = [], []
    for i, s in pk:
        if cur and s != cur[-1][1] and (i - cur[-1][0]) / fs <= COUNT_GAP_S:
            cur.append((i, s))
        elif cur and s == cur[-1][1] and (i - cur[-1][0]) / fs <= COUNT_GAP_S:
            # same direction twice: keep the larger-index one (a corrective step)
            cur[-1] = (i, s)
        else:
            cur = [(i, s)]
        if len(cur) > len(best):
            best = list(cur)
    if len(best) < 2:
        return None
    return len(best) // 2
