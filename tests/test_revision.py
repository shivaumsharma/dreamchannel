"""Exploratory helpers added 2026-12-22."""
import random
from dataclasses import replace

import numpy as np

from dreamchannel import revision as R
from dreamchannel.prompt_check import count_lr
from dreamchannel.replay import ReplayParams, replay, replay_one, zipf_cum


def _signal(n_cycles, at=10.0, dur=30.0):
    x = np.random.default_rng(0).normal(0, 1, int(dur * 50))
    for k in range(2 * n_cycles):
        a = int((at + 0.5 * k) * 50)
        x[a:a + 25] += 40 * (1 if k % 2 == 0 else -1)
    return x


class N:
    x, v = 1.0, 30.0


def test_chains_agree_with_registered_counter():
    for c in (1, 2, 3, 4):
        x = _signal(c)
        b = R.longest(R.chains(x, 11.0, N.x, N.v))
        assert (None if b is None else b[2] // 2) == count_lr(x, 11.0, N)


def test_overlap_drops_a_far_chain():
    assert R.overlapping([(1.0, 3.0, 5)], 8.0, "cnn") == []
    assert R.overlapping([(1.0, 5.0, 5)], 8.0, "cnn") == [(1.0, 5.0, 5)]


def test_raw_trim_removes_artifact_before_filtering():
    fs = 1000.0
    x = np.random.default_rng(1).normal(0, 10, 60000)
    bad = x.copy(); bad[-1000:] = 30000.0
    clean, _ = R.prep(x, fs, raw_trim_s=2.0)
    raw_first, _ = R.prep(bad, fs, raw_trim_s=2.0)
    after, _ = R.prep(bad, fs, post_trim_s=2.0)
    assert np.allclose(raw_first, clean)
    assert np.abs(after[-50:] - clean[-50:]).max() > 1.0


def test_one_session_at_a_time_and_lockout():
    p = ReplayParams(sens_open=1.0, lockout_s=60.0)
    for seed in range(200):
        r = random.Random(seed)
        al = sorted(r.uniform(0, 3600) for _ in range(60))
        s = replay_one(al, p, r, zipf_cum(8))["sessions"]
        assert all(b[0] >= a[1] + 60.0 for a, b in zip(s, s[1:]))


def test_no_alarms_no_false_sessions_and_perfect_channel():
    p = ReplayParams(sens_open=1.0, sens_answer=1.0, p_misperceive=0.0, rates=(1.0, 0.0))
    o = replay([], 1e5, p, 500, 0)
    assert o["false_sessions"] == 0 and o["wrong"] == 0 and o["correct"] == 1.0


def test_silent_misperceptions_cannot_cause_errors():
    p = replace(ReplayParams(), p_misperceive=1.0, p_emit=0.0, rates=(0.3, 0.0))
    assert replay([], 1e5, p, 2000, 0)["wrong"] == 0
