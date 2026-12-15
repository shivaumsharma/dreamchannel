import numpy as np

from dreamchannel.realtime import (UPDATE_S, WARMUP_S, causal_bandpass,
                                   causal_velocity, running_scales)

FS = 50


def test_causal_filters_ignore_the_future():
    rng = np.random.default_rng(0)
    x = rng.normal(size=5000)
    y = x.copy()
    y[3000:] += rng.normal(size=2000) * 10  # change only the future
    assert np.allclose(causal_bandpass(x, FS)[:3000], causal_bandpass(y, FS)[:3000])
    assert np.allclose(causal_velocity(x)[:3000], causal_velocity(y)[:3000])


def test_running_scales_use_only_past_rem():
    rng = np.random.default_rng(1)
    n = 30 * 60 * FS
    x = rng.normal(size=n)
    rem = np.zeros(n, bool)
    rem[: n // 2] = True
    sx1, sv1, ready1 = running_scales(x, rem)
    x2 = x.copy()
    x2[n // 2:] *= 50  # change everything after t = n/2
    sx2, sv2, ready2 = running_scales(x2, rem)
    t = n // 2
    assert np.array_equal(ready1[:t], ready2[:t])
    assert np.allclose(sx1[:t][ready1[:t]], sx2[:t][ready2[:t]])
    # No scale before the warm-up amount of REM history exists.
    first = np.flatnonzero(ready1)[0]
    assert first >= WARMUP_S * FS
    assert first % (UPDATE_S * FS) == 0
