"""Run policies over many simulated lucid dreams and report per-dream outcomes."""
from __future__ import annotations

import numpy as np

from .channel import ChannelParams, DreamChannel
from .policies import POLICIES


def run_dream(policy, channel: DreamChannel, truth: int):
    """Returns the committed intent, or None if the dream ended first."""
    while channel.remaining > 0:
        labels, n = policy.question()
        ans = channel.ask(labels[truth], n)
        policy.observe(labels, ans)
        d = policy.decision()
        if d is not None:
            return d
    return None


def evaluate(policy_name: str, menu_size: int, params: ChannelParams,
             prior=None, n_dreams: int = 20000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    p = (np.ones(menu_size) if prior is None else np.asarray(prior, float))
    p = p / p.sum()
    make = POLICIES[policy_name]
    correct = wrong = 0
    for _ in range(n_dreams):
        truth = int(rng.choice(menu_size, p=p))
        d = run_dream(make(menu_size, prior), DreamChannel(params, rng), truth)
        if d is None:
            continue
        correct += d == truth
        wrong += d != truth
    return {
        "policy": policy_name, "menu": menu_size,
        "correct": correct / n_dreams, "wrong": wrong / n_dreams,
        "no_commit": 1 - (correct + wrong) / n_dreams,
    }


def zipf_prior(k: int, s: float = 1.5):
    """A skewed prior: what a good context model might give. Placeholder."""
    w = 1 / np.arange(1, k + 1) ** s
    return w / w.sum()


def main():
    params = ChannelParams()
    print("policy          menu prior   correct  wrong  no_commit")
    for k in (2, 4, 8):
        for prior_name, prior in (("flat", None), ("zipf", zipf_prior(k))):
            for name in POLICIES:
                r = evaluate(name, k, params, prior, n_dreams=5000)
                print(f"{name:15s} {k:4d} {prior_name:5s} "
                      f"{r['correct']:8.3f} {r['wrong']:6.3f} {r['no_commit']:9.3f}")


if __name__ == "__main__":
    main()
