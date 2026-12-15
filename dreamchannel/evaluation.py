"""Frozen analysis for the real in-dream test (TWC_USA). Written and committed
BEFORE any labels exist, so the analysis cannot be adapted to the labels.

Pre-registered rules
--------------------
Signal definition (primary): a labelled signal with lr_count >= 2 and not
  marked ambiguous, starting inside a page's white core.
Secondary: also counts ambiguous signals with lr_count >= 2.
Excluded from scoring entirely (neither hit nor false alarm): signals with
  lr_count 1 or unset, and pages flagged unscorable.
Developer-seen pages (seen_by_dev): dropped, unless a second rater labelled
  them, in which case only that rater's labels are used for those pages.
Two raters: primary positives are signals both raters marked (any overlap);
  agreement is reported as page-level Cohen's kappa (signal yes/no).
One rater: that rater's labels, seen pages dropped.
Hit: a detector event within [start - 0.5 s, end + 2.0 s] of a positive.
False alarm: a detector event in a scored core that is not within that
  window of ANY labelled signal (of any count or ambiguity).
Detectors: saccade_chain, template, cnn (PRIMARY), and cnn_all (SECONDARY,
  same architecture trained on every synthetic shape family; added
  2026-12-14, before any labels, after the shape stress test).
Thresholds: taken unchanged from results/fa_benchmark_hmc.json (90% and
  70% synthetic targets). Nothing is tuned on TWC_USA.
Normalisation: per recording, over the whole recording (TWC_USA has no
  sleep staging), unlike HMC where it is REM-only. Stated as a limitation.
Intervals: Clopper-Pearson for sensitivity, exact Poisson for false alarms
  per hour of scored core time (which includes non-REM time).
Breakdown: a positive starting within 40 s after a maths prompt is an
  "answer"; otherwise "other" (mostly lucidity signals). Report both.
"""
from __future__ import annotations

import csv
from collections import defaultdict

import numpy as np
from scipy.stats import beta, chi2

PRE_S, POST_S = 0.5, 2.0


def clopper_pearson(k: int, n: int, a: float = 0.05):
    if n == 0:
        return (float("nan"), float("nan"))
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return (float(lo), float(hi))


def poisson_rate_ci(k: int, hours: float, a: float = 0.05):
    lo = 0.0 if k == 0 else chi2.ppf(a / 2, 2 * k) / 2
    hi = chi2.ppf(1 - a / 2, 2 * k + 2) / 2
    return (float(lo / hours), float(hi / hours))


def read_labels(path):
    """Viewer export -> {page_id: {"flag": str, "signals": [dict]}}."""
    out = defaultdict(lambda: {"flag": "", "signals": []})
    rater = None
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rater = r["rater"] or rater
            pg = out[r["page_id"]]
            pg["flag"] = r["page_flag"]
            if r["signal"]:
                pg["signals"].append({
                    "start": float(r["start_s"]), "end": float(r["end_s"]),
                    "n": int(r["lr_count"]) if r["lr_count"] else None,
                    "amb": r["ambiguous"] == "1"})
    return rater, dict(out)


def is_positive(sig, include_ambiguous=False):
    return sig["n"] is not None and sig["n"] >= 2 and (include_ambiguous or not sig["amb"])


def overlaps(a, b):
    return a["start"] <= b["end"] and b["start"] <= a["end"]


def consensus(sigs_a, sigs_b, include_ambiguous=False):
    """Positives marked by both raters (any overlap); keeps rater A's span."""
    pb = [s for s in sigs_b if is_positive(s, include_ambiguous)]
    return [s for s in sigs_a if is_positive(s, include_ambiguous)
            and any(overlaps(s, t) for t in pb)]


def cohen_kappa(a: list[bool], b: list[bool]) -> float:
    a, b = np.asarray(a), np.asarray(b)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def score_page(det_times, positives, all_signals):
    """det_times and signal spans are in page-core seconds.
    Returns (hits per positive as bools, number of false alarms)."""
    hits = [any(p["start"] - PRE_S <= t <= p["end"] + POST_S for t in det_times)
            for p in positives]
    fa = sum(not any(s["start"] - PRE_S <= t <= s["end"] + POST_S
                     for s in all_signals) for t in det_times)
    return hits, fa
