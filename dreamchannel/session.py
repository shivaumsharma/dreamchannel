"""Whole-session model: the detector watches REM, opens a dialogue when it
thinks it sees the lucidity signal, and acts on what it decodes.

This replaces the earlier assumption (Raduga 2026's 22% of dreams with one
made-up signal) as the ONLY source of spurious input. Spurious input now has
three sources:

1. Detector false alarms, a Poisson process at `fa_per_h` per hour of REM.
   The rates come from the HMC benchmark (real REM): about 0.5/h (CNN at its
   90% synthetic-sensitivity threshold), 7/h (saccade chain at 70%), 35/h
   (saccade chain at 90%).
2. Dreamer misperceptions (Raduga et al. 2026, IJoDR 19(1), Table 1: 4 of 18
   lucid dreams had "false perceptions of sounds or Remmyo words"): the dreamer
   takes dream content for a prompt and answers it. That answer is a real,
   deliberate signal, so a detector cannot reject it. Our assumption: each
   misperception produces an answer. Switchable (`dream_made`).
3. False session starts: a false alarm during non-lucid REM opens a dialogue
   with someone who isn't lucid. Everything decoded in it is noise.

Detector misses: a genuine answer or lucidity signal is caught with
probability `sens`. Real in-dream sensitivity is unknown until the TWC_USA
labels are scored, so it is swept.

Echo handshake (optional): after a detected opening signal, the system plays
1..m beeps and waits for the dreamer to echo the count, up to `retries`
times. A dialogue opens only on a matching echo. Each attempt costs one
prompt of the lucid dream.

Assumptions (ours): REM monitored per real lucid dream `rem_min_per_lucid`
(default 60 min; Konkoly 2021 had 15 lucid dreams in 57 sessions with REM);
a false session runs as long as a typical lucid dream would.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from .channel import NONE, ChannelParams, DreamChannel
from .policies import POLICIES
from .sim import zipf_prior


@dataclass(frozen=True)
class SessionParams:
    fa_per_h: float = 0.5
    sens: float = 0.8
    dream_made: bool = True
    rem_min_per_lucid: float = 60.0
    handshake_m: int = 0          # 0 = no handshake; else 1..m beeps
    handshake_retries: int = 2
    stop_after_silence: int = 0   # 0 = never; else end after k silent prompts in a row
    # Live-staging error: wake time per lucid dream that the system takes for
    # REM, during which the detector false-alarms at fa_wake_per_h (default off).
    wake_min_per_lucid: float = 0.0
    fa_wake_per_h: float = 0.0


class DetectorChannel(DreamChannel):
    """A lucid dream seen through an imperfect detector."""

    def __init__(self, params: ChannelParams, rng, sp: SessionParams):
        if not sp.dream_made:
            params = replace(params, p_false_signal_dream=0.0)
        super().__init__(params, rng)
        self.sp = sp
        self.q_fa = 1 - math.exp(-sp.fa_per_h * params.prompt_s / 3600)

    def ask(self, truth, n_options):
        a = super().ask(truth, n_options)
        if a is not NONE and self.rng.random() > self.sp.sens:
            a = NONE  # detector missed a real response
        if a is NONE and self.rng.random() < self.q_fa:
            a = int(self.rng.integers(n_options))  # false alarm read as an answer
        return a


class NullChannel(DreamChannel):
    """A false session: the sleeper is not lucid; only false alarms come back."""

    def __init__(self, params: ChannelParams, rng, sp: SessionParams, fa_per_h=None):
        super().__init__(params, rng)
        rate = sp.fa_per_h if fa_per_h is None else fa_per_h
        self.q_fa = 1 - math.exp(-rate * params.prompt_s / 3600)

    def ask(self, truth, n_options):
        if self.remaining <= 0:
            raise RuntimeError("session has ended")
        self._i += 1
        if self.rng.random() < self.q_fa:
            return int(self.rng.integers(n_options))
        return NONE


def handshake(ch: DreamChannel, sp: SessionParams, rng) -> bool:
    """True if an echo matches within the allowed attempts."""
    if sp.handshake_m <= 0:
        return True
    for _ in range(sp.handshake_retries):
        if ch.remaining <= 0:
            return False
        target = int(rng.integers(sp.handshake_m))
        if ch.ask(target, sp.handshake_m) == target:
            return True
    return False


def run_dialogue(policy, ch, truth, stop_after_silence: int = 0):
    silent = 0
    while ch.remaining > 0:
        labels, n = policy.question()
        ans = ch.ask(labels[truth], n)
        policy.observe(labels, ans)
        silent = silent + 1 if ans is NONE else 0
        if stop_after_silence and silent >= stop_after_silence:
            return None
        d = policy.decision()
        if d is not None:
            return d
    return None


def evaluate_sessions(policy_name: str, menu: int, sp: SessionParams,
                      params: ChannelParams = ChannelParams(), prior=None,
                      n_lucid: int = 20000, seed: int = 0) -> dict:
    """Per real lucid dream: correct and wrong commits in true sessions, plus
    false sessions opened and wrong commits made in them."""
    rng = np.random.default_rng(seed)
    p = np.ones(menu) if prior is None else np.asarray(prior, float)
    p = p / p.sum()
    make = POLICIES[policy_name]
    lam_false_starts = sp.fa_per_h * sp.rem_min_per_lucid / 60
    correct = wrong = opened = false_opened = false_wrong = 0
    for _ in range(n_lucid):
        truth = int(rng.choice(menu, p=p))
        # True lucid dream: the opening signal must be detected first.
        if rng.random() < sp.sens:
            ch = DetectorChannel(params, rng, sp)
            if handshake(ch, sp, rng):
                opened += 1
                d = run_dialogue(make(menu, prior), ch, truth, sp.stop_after_silence)
                if d is not None:
                    correct += d == truth
                    wrong += d != truth
        # False starts during the REM monitored for this lucid dream.
        n_rem = rng.poisson(lam_false_starts)
        n_wake = (rng.poisson(sp.fa_wake_per_h * sp.wake_min_per_lucid / 60)
                  if sp.wake_min_per_lucid > 0 else 0)
        for k in range(n_rem + n_wake):
            nch = NullChannel(params, rng, sp, None if k < n_rem else sp.fa_wake_per_h)
            if handshake(nch, sp, rng):
                false_opened += 1
                d = run_dialogue(make(menu, prior), nch, int(rng.choice(menu, p=p)),
                                 sp.stop_after_silence)
                false_wrong += d is not None
    n = n_lucid
    return {"policy": policy_name, "menu": menu, "fa_per_h": sp.fa_per_h,
            "sens": sp.sens, "handshake_m": sp.handshake_m,
            "dream_made": sp.dream_made, "stop_after_silence": sp.stop_after_silence,
            "true_opened": opened / n, "correct": correct / n, "wrong": wrong / n,
            "false_sessions": false_opened / n, "false_wrong": false_wrong / n,
            "total_wrong": (wrong + false_wrong) / n}
