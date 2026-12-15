import math

from dreamchannel.evaluation import (clopper_pearson, cohen_kappa, consensus,
                                     is_positive, poisson_rate_ci, score_page)


def sig(s, e, n=2, amb=False):
    return {"start": s, "end": e, "n": n, "amb": amb}


def test_positive_definition():
    assert is_positive(sig(0, 1, 2))
    assert not is_positive(sig(0, 1, 1))
    assert not is_positive(sig(0, 1, None))
    assert not is_positive(sig(0, 1, 3, amb=True))
    assert is_positive(sig(0, 1, 3, amb=True), include_ambiguous=True)


def test_score_page_hits_and_false_alarms():
    pos = [sig(10, 13)]
    all_sigs = pos + [sig(30, 31, n=1)]  # a count-1 signal: excluded, not FA
    hits, fa = score_page([12.0, 30.5, 45.0], pos, all_sigs)
    assert hits == [True] and fa == 1  # only 45.0 is a false alarm
    hits, fa = score_page([14.9], pos, all_sigs)  # within end + 2 s
    assert hits == [True] and fa == 0
    hits, fa = score_page([15.5], pos, all_sigs)  # just past the window
    assert hits == [False] and fa == 1


def test_consensus_needs_both_raters():
    a = [sig(10, 13), sig(20, 22)]
    b = [sig(12, 14)]
    assert consensus(a, b) == [a[0]]


def test_intervals():
    lo, hi = clopper_pearson(10, 12)
    assert math.isclose(lo, 0.516, abs_tol=0.005) and math.isclose(hi, 0.979, abs_tol=0.005)
    assert poisson_rate_ci(0, 1.5)[1] > 2.4


def test_kappa_perfect_and_chance():
    assert cohen_kappa([True, False, True], [True, False, True]) == 1.0
    assert abs(cohen_kappa([True, False], [False, True]) + 1.0) < 1e-9
