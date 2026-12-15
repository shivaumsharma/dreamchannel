import numpy as np
import pytest

from dreamchannel.channel import NONE, ChannelParams, DreamChannel
from dreamchannel.sim import evaluate


def test_outcome_rates_match_konkoly_counts():
    params = ChannelParams(p_false_signal_dream=0.0, dur_min_s=10_000,
                           dur_max_s=10_000)  # one long dream, many prompts
    ch = DreamChannel(params, np.random.default_rng(1))
    out = [ch.ask(0, 4) for _ in range(ch.n_prompts)]
    n = len(out)
    assert abs(sum(a == 0 for a in out) / n - 29 / 158) < 0.03
    assert abs(sum(a is NONE for a in out) / n - (96 + 28) / 158) < 0.03


def test_mean_prompts_per_dream_near_four():
    rng = np.random.default_rng(2)
    n = np.mean([DreamChannel(ChannelParams(), rng).n_prompts
                 for _ in range(5000)])
    assert 3.0 < n < 4.2  # 113 s / 30 s, floored and clipped


def test_bad_probabilities_rejected():
    with pytest.raises(ValueError):
        ChannelParams(p_none=0.9)


def test_perfect_channel_long_dream_always_correct():
    # Long dream on purpose: with eps=0.2 and threshold 0.9, bayes_split needs
    # ~5 clear answers even on a perfect channel, more than a 113 s dream gives.
    perfect = ChannelParams(p_correct=1.0, p_wrong=0.0, p_ambiguous=0.0,
                            p_none=0.0, p_false_signal_dream=0.0,
                            dur_min_s=600, dur_max_s=600)
    for name in ("fixed_count", "bayes_split"):
        r = evaluate(name, 4, perfect, n_dreams=500)
        assert r["correct"] == 1.0, name


def test_rates_sum_to_one():
    r = evaluate("bayes_split", 4, ChannelParams(), n_dreams=500)
    assert abs(r["correct"] + r["wrong"] + r["no_commit"] - 1) < 1e-9
