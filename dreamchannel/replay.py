"""Time-ordered session replay (exploratory, 2026-12-22; simulated).

session.py opens a separate dialogue for every false alarm, so sessions can
overlap. Here one alarm stream is replayed in time order with one active
session at a time and a lockout after each session. Alarms come from a list
of times, for example real detector alarms on REM without signals, so their
clustering is kept.

Our assumptions: one opening signal at the start of the lucid dream; a
session ends at a commit or after `cap_s`; an alarm during a silent prompt is
read as a random answer; later correct commits in one dream are not counted
again.
"""
from __future__ import annotations

import bisect
import math
import random
from dataclasses import dataclass

POOLED = (29 / 158, 5 / 158)     # correct, wrong per prompt, Konkoly 2021, all teams
US_MATH = (6 / 31, 1 / 31)       # USA team, trials in signal-verified lucid REM


@dataclass(frozen=True)
class ReplayParams:
    sens_open: float = 0.8       # opening signal caught
    sens_answer: float = 0.8     # answer caught
    count_acc: float = 1.0       # caught answer counted correctly
    p_misperceive: float = 4 / 18
    p_emit: float = 1.0          # a misperception produces an eye signal
    rates: tuple = POOLED
    lockout_s: float = 60.0
    cap_s: float = 180.0
    prompt_s: float = 30.0
    rem_s: float = 3600.0        # REM monitored per lucid dream
    votes: int = 1               # 2 = each answer asked twice
    menu: int = 8


def dream_length(r: random.Random) -> float:
    s = 0.6
    return min(385.0, max(25.0, r.lognormvariate(math.log(113.0) - s * s / 2, s)))


def replay_one(alarms, p: ReplayParams, r: random.Random, cum):
    """One monitored stretch holding one lucid dream. alarms: sorted times in
    [0, rem_s). Returns a dict of counts."""
    D = dream_length(r)
    L = r.uniform(0, p.rem_s - D)
    truth = bisect.bisect(cum, r.random())
    mis = r.uniform(L, L + D) if r.random() < p.p_misperceive else None
    starts = [(t, False) for t in alarms]
    if r.random() < p.sens_open:
        bisect.insort(starts, (L, True))
    out = {"correct": 0, "wrong": 0, "false_sessions": 0, "true_opened": 0, "blocked": 0, "sessions": []}
    free = 0.0
    for s, real in starts:
        if s < free:
            out["blocked"] += real
            continue
        votes, k, end = {}, 0, s + p.cap_s
        lucid_session = L <= s < L + D
        out["true_opened"] += lucid_session
        out["false_sessions"] += not lucid_session
        while s + k * p.prompt_s < s + p.cap_s:
            q = s + k * p.prompt_s
            lucid = L <= q and (q + p.prompt_s <= L + D or (real and k == 0))
            ans, genuine = None, False
            if lucid:
                if mis is not None and q <= mis < q + p.prompt_s:
                    if r.random() < p.p_emit:
                        ans = r.randrange(p.menu)
                else:
                    u = r.random()
                    if u < p.rates[0]:
                        ans = truth
                    elif u < p.rates[0] + p.rates[1]:
                        ans = (truth + r.randrange(1, p.menu)) % p.menu
                if ans is not None and r.random() >= p.sens_answer:
                    ans = None
                if ans is not None:
                    genuine = True
                    if r.random() >= p.count_acc:
                        ans = (ans + r.randrange(1, p.menu)) % p.menu
            if ans is None:  # the alarm that opened the session is not an answer
                i = bisect.bisect_right(alarms, q)
                if i < len(alarms) and alarms[i] < q + p.prompt_s:
                    ans = r.randrange(p.menu)
            k += 1
            if ans is None:
                continue
            votes.setdefault(ans, []).append(genuine)
            if len(votes[ans]) >= p.votes:
                end = q + p.prompt_s
                if ans == truth and all(votes[ans]):
                    out["correct"] = 1
                else:
                    out["wrong"] += 1
                break
        out["sessions"].append((s, end))
        free = end + p.lockout_s
    return out


def zipf_cum(k, s=1.5):
    w = [1 / i ** s for i in range(1, k + 1)]
    t, c = 0.0, []
    for x in w:
        t += x / sum(w)
        c.append(t)
    c[-1] = 1.0
    return c


def replay(stream, total_s, p: ReplayParams, n: int, seed: int):
    """n lucid dreams, each in a random stretch of a long alarm stream."""
    r, cum = random.Random(seed), zipf_cum(p.menu)
    tot = {"correct": 0, "wrong": 0, "false_sessions": 0, "true_opened": 0, "blocked": 0}
    for _ in range(n):
        a = r.uniform(0, total_s - p.rem_s)
        i, j = bisect.bisect_left(stream, a), bisect.bisect_left(stream, a + p.rem_s)
        o = replay_one([t - a for t in stream[i:j]], p, r, cum)
        for k in tot:
            tot[k] += o[k]
    c = tot["correct"] + tot["wrong"]
    return {**{k: v / n for k, v in tot.items()}, "precision": tot["correct"] / c if c else None, "commits": c}
