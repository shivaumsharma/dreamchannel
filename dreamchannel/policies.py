"""Dialogue policies. A policy never sees the true intent, only decoded answers.

Each turn a policy returns a question: a labelling of every menu item with an
answer symbol, plus the number of symbols. The dreamer (simulated) sends the
symbol of their true intent through the noisy channel.
"""
from __future__ import annotations

import numpy as np

from .channel import NONE


class FixedCountList:
    """Konkoly-style: "signal the number of the item you want".

    One k-ary question, repeated until a clear answer arrives. With
    `confirmations=2` it commits only after two matching clear answers.
    """

    name = "fixed_count"

    def __init__(self, menu_size: int, prior=None, confirmations: int = 1):
        self.k = menu_size
        self.need = confirmations
        self.counts = np.zeros(menu_size, dtype=int)

    def question(self):
        return list(range(self.k)), self.k

    def observe(self, labels, answer):
        if answer is not NONE:
            self.counts[answer] += 1

    def decision(self):
        best = int(self.counts.argmax())
        return best if self.counts[best] >= self.need else None


class BayesSplit:
    """Noise-aware yes/no questioning over a posterior on intents.

    Asks the yes/no split that best halves posterior mass, treats silence as
    no information, and commits only when one intent's posterior reaches
    `threshold`. `prior` is where an LLM-built context model would plug in.
    """

    name = "bayes_split"

    def __init__(self, menu_size: int, prior=None, eps: float = 0.2,
                 threshold: float = 0.9):
        p = np.ones(menu_size) if prior is None else np.asarray(prior, float)
        self.post = p / p.sum()
        self.eps = eps  # P(clear answer is wrong); covers made-up signals
        self.threshold = threshold

    def question(self):
        order = np.argsort(-self.post)
        labels = np.zeros(len(self.post), dtype=int)
        mass_yes = 0.0
        for i in order:  # greedy balanced split; yes = 1
            if mass_yes + self.post[i] <= 0.5 or mass_yes == 0.0:
                labels[i] = 1
                mass_yes += self.post[i]
        return labels.tolist(), 2

    def observe(self, labels, answer):
        if answer is NONE:
            return
        labels = np.asarray(labels)
        like = np.where(labels == answer, 1 - self.eps, self.eps)
        self.post = self.post * like
        self.post /= self.post.sum()

    def decision(self):
        best = int(self.post.argmax())
        return best if self.post[best] >= self.threshold else None


POLICIES = {
    "fixed_count": FixedCountList,
    "fixed_count_x2": lambda k, prior=None: FixedCountList(k, prior, 2),
    "bayes_split": BayesSplit,
}
