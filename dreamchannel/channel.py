"""Noisy dream channel, built from published counts.

Each prompt the system plays gets one of four outcomes from the dreamer:
correct, wrong, ambiguous, or no response. The rates come from the table
counts in Konkoly et al. 2021 (Current Biology). Ambiguous and no-response
outcomes carry no usable information, so the decoder treats both as
"no answer", never as "no".

Modelling choices (ours, not published):
- Lucid dream duration is lognormal, fitted to mean 113 s and clipped to the
  observed 25-385 s range (Carr et al. 2020).
- A wrong answer is uniform over the other options.
- A dream with a made-up signal (Raduga 2026: 4 of 18) replaces one random
  prompt's outcome with a uniformly random answer that looks clear.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

NONE = None  # a prompt with no usable answer


@dataclass(frozen=True)
class ChannelParams:
    p_correct: float = 29 / 158
    p_wrong: float = 5 / 158
    p_ambiguous: float = 28 / 158
    p_none: float = 96 / 158
    prompt_s: float = 30.0
    dur_mean_s: float = 113.0
    dur_min_s: float = 25.0
    dur_max_s: float = 385.0
    dur_sigma: float = 0.6  # lognormal spread; assumption
    p_false_signal_dream: float = 4 / 18
    # Probability that a misperceived answer is repeated on the next prompt
    # (chained). 0 = independent errors (default; assumption swept in v1.1).
    p_false_repeat: float = 0.0

    def __post_init__(self):
        total = self.p_correct + self.p_wrong + self.p_ambiguous + self.p_none
        if not math.isclose(total, 1.0, abs_tol=1e-9):
            raise ValueError(f"outcome probabilities sum to {total}, not 1")

    def scaled(self, none_scale: float) -> "ChannelParams":
        """Scale the no-response rate and renormalise the rest, for sweeps."""
        p_none = min(0.99, self.p_none * none_scale)
        rest = self.p_correct + self.p_wrong + self.p_ambiguous
        k = (1 - p_none) / rest
        return ChannelParams(
            p_correct=self.p_correct * k, p_wrong=self.p_wrong * k,
            p_ambiguous=self.p_ambiguous * k, p_none=p_none,
            prompt_s=self.prompt_s, dur_mean_s=self.dur_mean_s,
            dur_min_s=self.dur_min_s, dur_max_s=self.dur_max_s,
            dur_sigma=self.dur_sigma,
            p_false_signal_dream=self.p_false_signal_dream,
            p_false_repeat=self.p_false_repeat,
        )


class DreamChannel:
    """One simulated lucid dream: a fixed number of prompts."""

    def __init__(self, params: ChannelParams, rng: np.random.Generator):
        self.p = params
        self.rng = rng
        mu = math.log(params.dur_mean_s) - params.dur_sigma ** 2 / 2
        dur = float(np.clip(rng.lognormal(mu, params.dur_sigma),
                            params.dur_min_s, params.dur_max_s))
        self.duration_s = dur
        self.n_prompts = max(1, int(dur // params.prompt_s))
        self.false_at = (int(rng.integers(self.n_prompts))
                         if rng.random() < params.p_false_signal_dream else -1)
        self._i = 0
        self._false_val = None

    @property
    def remaining(self) -> int:
        return self.n_prompts - self._i

    def ask(self, truth: int, n_options: int):
        """Send one prompt whose true answer is `truth` in [0, n_options).

        Returns the decoded answer (an int) or NONE.
        """
        if self.remaining <= 0:
            raise RuntimeError("lucid dream has ended")
        i, self._i = self._i, self._i + 1
        others = [a for a in range(n_options) if a != truth]
        if i == self.false_at:
            v = int(self.rng.integers(n_options))
            self._false_val = v
            return v
        if (self._false_val is not None and self.p.p_false_repeat > 0
                and i == self.false_at + 1 and self.rng.random() < self.p.p_false_repeat):
            self.false_at = i  # the same misperception carries on
            return self._false_val % n_options
        u = self.rng.random()
        p = self.p
        if u < p.p_correct:
            return truth
        if u < p.p_correct + p.p_wrong:
            return int(self.rng.choice(others))
        return NONE
