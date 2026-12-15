import numpy as np

from dreamchannel.detect.detectors import FS, Norm
from dreamchannel.detect.synth import inject
from dreamchannel.prompt_check import (ANSWER_S, CONTROL_CLEAR_S, CONTROL_NEAR_S, answer_windows,
                                       control_windows, correct_answer, count_lr,
                                       owning_prompt)


def test_answer_key_switches_after_case_8():
    assert correct_answer(1, 2) == 5      # 3+2
    assert correct_answer(9, 2) == 4      # 3+1
    assert correct_answer(8, 13) == 8     # 8-0
    assert correct_answer(33, 20) == 1    # 1+0


def test_answer_windows_merge_bursts():
    w = answer_windows([100, 120, 300], 1000)
    assert w == [(100, 120 + ANSWER_S), (300, 300 + ANSWER_S)]
    assert answer_windows([990], 1000) == [(990, 1000)]


def test_control_windows_keep_clear_of_prompts():
    pts = [500.0, 1500.0]
    for a, b in control_windows(pts, 3000):
        for p in pts:
            assert b <= p - CONTROL_CLEAR_S or a >= p + ANSWER_S + CONTROL_CLEAR_S
        assert a >= CONTROL_CLEAR_S and b <= 3000 - CONTROL_CLEAR_S
        assert min(abs(p - (a + b) / 2) for p in pts) <= CONTROL_NEAR_S
    assert control_windows(pts, 3000)


def test_owning_prompt_is_latest_within_window():
    pr = [(100.0, 3), (110.0, 7)]
    assert owning_prompt(115, pr) == (110.0, 7)
    assert owning_prompt(105, pr) == (100.0, 3)
    assert owning_prompt(200, pr) is None


def test_count_lr_reads_synthetic_counts():
    rng = np.random.default_rng(0)
    ok = tot = 0
    for n in (1, 2, 3, 4):
        for _ in range(15):
            bg = rng.normal(size=40 * FS) * 5
            y, on, off = inject(bg, rng, 80.0, n)
            c = count_lr(y, (on + off) / 2, Norm(bg))
            ok += c == n
            tot += 1
    assert ok / tot >= 0.85


def test_real_family_makes_lr_sequences():
    from dreamchannel.detect.synth import raw_family, set_real_shapes
    t = np.linspace(-3, 3, 30)
    base = 1 / (1 + np.exp(-4 * t))
    set_real_shapes(np.stack([base, base * 1.05, np.clip(base * 1.1, 0, 1.1)]))
    rng = np.random.default_rng(0)
    for n in (1, 2, 3):
        x, dur = raw_family("real", n, 100.0, rng)
        assert abs(x[0]) < 1e-9 and abs(x[-1]) < 15
        assert x.max() > 90 and x.min() < -90
        assert dur == len(x) / FS
