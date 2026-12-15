import numpy as np

from dreamchannel.detect.detectors import (FS, Norm, SaccadeChain,
                                           TemplateMatch, events)
from dreamchannel.detect.synth import bandpass, inject, raw_lr


def noise(n, seed=0):
    return bandpass(np.random.default_rng(seed).normal(0, 1, n))


def test_raw_lr_alternates_and_returns_to_centre():
    x, dur = raw_lr(2, 10.0, np.random.default_rng(0))
    assert x.max() > 9 and x.min() < -9 and abs(x[-1]) < 1e-6
    assert 1.0 < dur < 6.0


def test_inject_places_signal_inside_background():
    bg = noise(60 * FS)
    y, on, off = inject(bg, np.random.default_rng(1), amp=8.0, n_cycles=2)
    assert 2.0 <= on < off <= 58.0
    assert np.abs(y - bg).max() > 3.0


def test_clipping_limits_the_added_signal():
    bg = np.zeros(60 * FS)
    rng = np.random.default_rng(2)
    y, *_ = inject(bg, rng, amp=10.0, n_cycles=2, clip_at=4.0)
    assert np.abs(y).max() < 8.0  # 2*clip after band-pass overshoot, < 2*amp


def _check_detects(det):
    bg = noise(120 * FS, seed=3)
    norm = Norm(bg)
    y, on, off = inject(bg, np.random.default_rng(4), amp=8 * norm.x, n_cycles=3)
    s_sig = det.score(y, norm)
    s_bg = det.score(bg, norm)
    win = slice(int(on * FS), int((off + 1) * FS))
    assert s_sig[win].max() > s_bg.max(), det.name


def test_saccade_chain_detects_clear_signal_over_noise():
    _check_detects(SaccadeChain())


def test_template_detects_clear_signal_over_noise():
    _check_detects(TemplateMatch())


def test_events_merges_within_refractory():
    s = np.zeros(20 * FS)
    s[[100, 110, 400]] = 1.0
    assert events(s, 0.5, refractory_s=3.0) == [2.0, 8.0]


def test_every_family_generates_alternating_signal():
    import numpy as np
    from dreamchannel.detect.synth import FAMILIES, raw_family
    rng = np.random.default_rng(3)
    for fam in FAMILIES:
        x, dur = raw_family(fam, 2, 10.0, rng)
        assert dur > 0.5 and np.isfinite(x).all(), fam
        assert x.max() > 3 and x.min() < -3, fam  # goes both ways
        assert abs(x[-1]) < 1.0, fam              # ends near centre
