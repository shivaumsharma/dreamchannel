"""Exploratory analyses A1-A4 and A6 of 2026-12-22 on TWC_USA (not registered).
Reads twc_extract.json; writes a1..a4, a6 JSON files, the event list and the
answer-code table to the same folder. Registered results are read, not changed.
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from dreamchannel.prompt_check import (ANSWER_S, _EARLY, _LATE, _eval, answer_windows,  # noqa: E402
                                       control_windows, correct_answer, owning_prompt)
from dreamchannel.revision import low_priority, longest, overlapping  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results/revision_2026-12-22"
LABEL = "EXPLORATORY, added after the registered analysis, 2026-12-22"
N_PERM, N_BOOT, N_SHIFT = 10000, 100_000, 2000
DETS = ["cnn", "cnn_all", "saccade_chain", "template"]
MAIN = "raw_first_2s"


def dump(name, obj):
    (OUT / name).write_text(json.dumps({"label": LABEL, **obj}, indent=1, default=float))


def inside(t, spans):
    return any(a <= t < b for a, b in spans)


def half(c):
    return None if c is None else c[2] // 2


def cut(spans, t0):
    """Drop exposure before t0."""
    return [(max(a, t0), b) for a, b in spans if b > t0]


def subject(case):
    return case.split("_")[1]


def windows(c, dur, ready=0.0):
    pt = [t for t, _ in c["prompts"] if t < dur]
    return cut(answer_windows(pt, dur), ready), cut(control_windows(pt, dur), ready)


def answer_rows(cases, vkey, det, tgt, field="chains"):
    """One row per detection in an answer window, with the three credit rules."""
    rows = []
    for c in cases:
        v = c["v"][vkey]
        no, used = int(c["case"][4:6]), []
        aw, _ = windows(c, v["dur"])
        pr = [(t, k) for t, k in c["prompts"] if t < v["dur"]]
        for e in v["events"]:
            if e["det"] != det or e["tgt"] != tgt or not inside(e["t"], aw):
                continue
            own = owning_prompt(e["t"], pr)
            if own is None:
                continue
            chs = [tuple(x) for x in e[field]]
            best, near = longest(chs), longest(overlapping(chs, e["t"], det))
            dup = best is not None and any(best[0] <= b and best[1] >= a for a, b in used)
            if best is not None and not dup:
                used.append((best[0], best[1]))
            rows.append({"case": c["case"], "early": no <= 8, "event_s": e["t"], "prompt_s": own[0],
                         "code": own[1], "answer": correct_answer(no, own[1]),
                         "chain": best, "count": half(best), "chain_overlap": near,
                         "count_overlap": half(near), "chain_reused": dup})
    return rows


def match_test(rows, rng, key="count"):
    """The registered test: answers shuffled across detections."""
    cnt = np.array([-1 if r[key] is None else r[key] for r in rows])
    ans = np.array([r["answer"] for r in rows])
    if not len(rows):
        return {"events": 0, "matches": 0, "null_mean": 0.0, "p": None}
    k = int((cnt == ans).sum())
    null = (rng.permuted(np.tile(ans, (N_PERM, 1)), axis=1) == cnt).sum(1)
    return {"events": len(rows), "matches": k, "null_mean": round(float(null.mean()), 2),
            "p": round(float((null >= k).mean()), 4)}


def rate_row(cases, vkey, det, tgt):
    A = Am = C = Cm = 0.0
    for c in cases:
        v = c["v"][vkey]
        aw, cw = windows(c, v["dur"])
        E = [e["t"] for e in v["events"] if e["det"] == det and e["tgt"] == tgt]
        A += sum(inside(e, aw) for e in E); C += sum(inside(e, cw) for e in E)
        Am += sum(b - a for a, b in aw) / 60; Cm += sum(b - a for a, b in cw) / 60
    return {"answer_events": int(A), "control_events": int(C), "answer_min": round(Am, 2),
            "control_min": round(Cm, 2), "excess": round(A - C / Cm * Am, 1)}


def a1(D, cases):
    stored = {"registered": "twc_prompt_check.json", "corrected_2s_after_filter": "twc_prompt_check_corrected.json"}
    rows = []
    for mode in ("offline", "realtime"):
        for det in DETS:
            for tgt in (0.9, 0.7):
                for vn in D["variants"]:
                    r = {"mode": mode, "detector": det, "target": tgt, "variant": vn}
                    r.update(rate_row(cases, f"{vn}|{mode}", det, tgt))
                    r.update(match_test(answer_rows(cases, f"{vn}|{mode}", det, tgt),
                                        np.random.default_rng(2026)))
                    if vn in stored:
                        s = next(x for x in json.loads((ROOT / "results" / stored[vn]).read_text())["results"]
                                 if (x["mode"], x["detector"], x["target"]) == (mode, det, tgt))
                        r["stored"] = {k: s[k] for k in ("answer_events", "control_events", "excess_detections",
                                                         "arith_events", "arith_exact_matches", "arith_perm_p")}
                    rows.append(r)
    lost = {vn: [(c["case"], round(t, 2)) for c in cases for t, _ in c["prompts"]
                 if t >= c["v"][f"{vn}|offline"]["dur"]] for vn in D["variants"]}
    dump("a1_end_artifact.json", {"rows": rows, "prompts_cut_off": lost})
    for r in rows:
        print("A1", r["mode"][:4], r["detector"], r["target"], r["variant"], r["answer_events"], r["control_events"],
              r["excess"], r["matches"], r["null_mean"], r["p"])
    print("A1 prompts cut off", lost)


def a2(cases):
    rows, ev = [], []
    for mode in ("offline", "realtime"):
        for vn in ("corrected_2s_after_filter", MAIN):
            for det in DETS:
                for tgt in (0.9, 0.7):
                    R = answer_rows(cases, f"{vn}|{mode}", det, tgt)
                    for r in R:
                        ev.append({"mode": mode, "variant": vn, "detector": det, "target": tgt, **r})
                    uniq = [r for r in R if not r["chain_reused"]]
                    T = {"original": match_test(R, np.random.default_rng(2026)),
                         "a_overlap": match_test(R, np.random.default_rng(2026), "count_overlap"),
                         "b_credit_once": match_test(uniq, np.random.default_rng(2026)),
                         "a_and_b": match_test(uniq, np.random.default_rng(2026), "count_overlap"),
                         "answers_2_plus": match_test([r for r in R if r["answer"] >= 2], np.random.default_rng(2026)),
                         "answers_2_plus_a_and_b": match_test([r for r in uniq if r["answer"] >= 2],
                                                              np.random.default_rng(2026), "count_overlap")}
                    rows.append({"mode": mode, "variant": vn, "detector": det, "target": tgt,
                                 "events_reusing_a_chain": len(R) - len(uniq), "tests": T})
                    print("A2", mode[:4], vn[:9], det, tgt, "reused", len(R) - len(uniq),
                          {k: (v["matches"], v["null_mean"], v["p"]) for k, v in T.items()})
    dump("a2_chain_credit.json", {"rows": rows})
    with open(OUT / "twc_events.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["mode", "artifact_handling", "detector", "synthetic_target", "case", "event_s", "prompt_s",
                    "prompt_code", "correct_answer", "chain_start_s", "chain_end_s", "count",
                    "overlap_chain_start_s", "overlap_chain_end_s", "count_overlap", "chain_already_credited"])
        for r in ev:
            c, o = r["chain"] or ("", "", ""), r["chain_overlap"] or ("", "", "")
            w.writerow([r["mode"], r["variant"], r["detector"], r["target"], r["case"], round(r["event_s"], 2),
                        round(r["prompt_s"], 3), r["code"], r["answer"], c[0], c[1], r["count"], o[0], o[1],
                        r["count_overlap"], r["chain_reused"]])


def unit_perm(R, units, pool, rng):
    """Move each unit's detections together. units: unit id per row; pool:
    {unit: (block, answer)}. Answers are shuffled among units in a block."""
    ids = list(pool)
    pos = {u: i for i, u in enumerate(ids)}
    blk = np.array([pool[u][0] for u in ids]); ans = np.array([pool[u][1] for u in ids])
    ui = np.array([pos[u] for u in units])
    cnt = np.array([-1 if r["count"] is None else r["count"] for r in R])
    P = np.tile(ans, (N_PERM, 1))
    for b in np.unique(blk):
        ix = np.flatnonzero(blk == b)
        P[:, ix] = rng.permuted(P[:, ix], axis=1)
    null = (P[:, ui] == cnt).sum(1)
    k = int((ans[ui] == cnt).sum())
    return {"units": len(ids), "matches": k, "null_mean": round(float(null.mean()), 2),
            "p": round(float((null >= k).mean()), 4)}


def runs_of(cases):
    """prompt -> id of its run (consecutive prompts with the same question)."""
    out = {}
    for c in cases:
        j, last = -1, None
        for t, k in c["prompts"]:
            j += k != last
            last = k
            out[(c["case"], t)] = (c["case"], j)
    return out


def a3(cases):
    rn = runs_of(cases)
    rows = []
    for mode in ("offline", "realtime"):
        for vn in ("corrected_2s_after_filter", MAIN):
            for det in DETS:
                for tgt in (0.9, 0.7):
                    R = answer_rows(cases, f"{vn}|{mode}", det, tgt)
                    if not R:
                        continue
                    pu = [(r["case"], r["prompt_s"]) for r in R]
                    qu = [rn[u] for u in pu]
                    own = {u: (r["early"], r["answer"]) for u, r in zip(pu, R)}
                    ownq = {u: (r["early"], r["answer"]) for u, r in zip(qu, R)}
                    allp = {(c["case"], t): (int(c["case"][4:6]) <= 8, correct_answer(int(c["case"][4:6]), k))
                            for c in cases for t, k in c["prompts"]}
                    row = {"mode": mode, "variant": vn, "detector": det, "target": tgt,
                           "events": len(R), "prompts_with_detections": len(own),
                           "registered_event_level": match_test(R, np.random.default_rng(2026)),
                           "prompt_level_by_protocol": unit_perm(R, pu, own, np.random.default_rng(2026)),
                           "question_run_level_by_protocol": unit_perm(R, qu, ownq, np.random.default_rng(2026)),
                           "all_prompts_by_protocol": unit_perm(R, pu, allp, np.random.default_rng(2026))}
                    rows.append(row)
                    print("A3", mode[:4], vn[:9], det, tgt, len(R), len(own), len(ownq),
                          [row[k]["p"] for k in ("registered_event_level", "prompt_level_by_protocol",
                                                 "question_run_level_by_protocol", "all_prompts_by_protocol")])
    tab = []
    for early, name, key in ((True, "cases 01-08", _EARLY), (False, "cases 09-33", _LATE)):
        cnt = Counter(k for c in cases if (int(c["case"][4:6]) <= 8) == early for _, k in c["prompts"])
        for code in range(1, 21):
            tab.append({"protocol": name, "code": code, "problem": key[code],
                        "correct_answer": _eval(key[code]), "times_presented": cnt.get(code, 0)})
    with open(OUT / "answer_code_table.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, tab[0]); w.writeheader(); w.writerows(tab)
    freq = {p: dict(sorted(Counter({a: sum(t["times_presented"] for t in tab if t["protocol"] == p and
            t["correct_answer"] == a) for a in range(1, 9)}).items())) for p in ("cases 01-08", "cases 09-33")}
    dump("a3_prompt_permutation.json", {"rows": rows, "presented_by_correct_answer": freq,
         "note": "Blocks are protocol versions. A block defined by the question itself would hold one answer "
                 "only and test nothing, so repeats of a question are kept together as one unit instead."})
    print("A3 answers presented", freq)


def a4(D, cases):
    rng = np.random.default_rng(2026)
    subs = sorted({subject(c["case"]) for c in cases})
    si = np.array([subs.index(subject(c["case"])) for c in cases])
    draws = rng.integers(0, len(subs), (N_BOOT, len(subs)))
    W = np.stack([(draws == k).sum(1) for k in range(len(subs))], 1)
    ex = []
    for c in cases:
        dur = c["v"][f"{MAIN}|offline"]["dur"]
        ts = sorted(t for t, _ in c["prompts"] if t < dur)
        for i, t in enumerate(ts):
            ex.append({"case": c["case"], "to_next_prompt_s": ts[i + 1] - t if i + 1 < len(ts) else None,
                       "to_end_s": dur - t})
    avail = np.array([min(e["to_next_prompt_s"] or 1e9, e["to_end_s"]) for e in ex])
    exposure = {"recordings": len(cases), "participants": len(subs), "prompts": len(ex),
                "prompts_cut_by_next_prompt": int(sum((e["to_next_prompt_s"] or 1e9) < ANSWER_S for e in ex)),
                "prompts_cut_by_file_end": int(sum(e["to_end_s"] < ANSWER_S for e in ex)),
                "time_to_next_prompt_or_end_s": {q: round(float(np.quantile(avail, p)), 1) for q, p in
                                                 (("min", 0), ("q25", .25), ("median", .5), ("q75", .75), ("max", 1))}}
    print("A4 exposure", exposure)
    # The same shifted prompts for every detector, so windows are built once.
    g, shifts = np.random.default_rng(2026), []
    for _ in range(N_SHIFT):
        w = []
        for c in cases:
            dur = c["v"][f"{MAIN}|offline"]["dur"]
            s = g.uniform(60, dur - 60)
            pt = np.sort((np.array([t for t, _ in c["prompts"] if t < dur]) + s) % dur)
            # Exact binary times: control_windows can stall when p + 100 rounds to t.
            pt = np.round(pt * 256) / 256
            aw, cw = answer_windows(pt, dur), control_windows(pt, dur)
            w.append((aw, sum(b - a for a, b in aw) / 60, cw, sum(b - a for a, b in cw) / 60))
        shifts.append(w)
    rows = []
    for mode in ("offline", "realtime"):
        for vn in ("corrected_2s_after_filter", MAIN):
            for det in DETS:
                for tgt in (0.9, 0.7):
                    arr, E = [], []
                    for c in cases:
                        v = c["v"][f"{vn}|{mode}"]
                        aw, cw = windows(c, v["dur"])
                        e = [x["t"] for x in v["events"] if x["det"] == det and x["tgt"] == tgt]
                        E.append(e)
                        arr.append([sum(inside(t, aw) for t in e), sum(b - a for a, b in aw) / 60,
                                    sum(inside(t, cw) for t in e), sum(b - a for a, b in cw) / 60])
                    arr = np.array(arr, float)
                    has = arr[:, 3] > 0
                    S = np.zeros((len(subs), 4)); np.add.at(S, si, arr)
                    wi = np.where(has, arr[:, 0] - np.divide(arr[:, 2], arr[:, 3], where=has, out=np.zeros(len(arr))) * arr[:, 1], 0)
                    Wi = np.zeros(len(subs)); np.add.at(Wi, si, wi)
                    B = W @ S
                    pooled = arr[:, 0].sum() - arr[:, 2].sum() / arr[:, 3].sum() * arr[:, 1].sum()
                    pb = B[:, 0] - np.divide(B[:, 2], B[:, 3], where=B[:, 3] > 0, out=np.zeros(N_BOOT)) * B[:, 1]
                    wb = W @ Wi
                    ci = lambda z: [round(float(np.quantile(z, q)), 1) for q in (.025, .975)]
                    row = {"mode": mode, "variant": vn, "detector": det, "target": tgt,
                           "pooled_excess": round(float(pooled), 1), "pooled_ci95_participants": ci(pb),
                           "within_recording_excess": round(float(wi.sum()), 1),
                           "within_ci95_participants": ci(wb),
                           "recordings_with_controls": int(has.sum()),
                           "answer_events_in_recordings_without_controls": int(arr[~has, 0].sum()),
                           "distinct_prompts_with_detections": len({(r["case"], r["prompt_s"]) for r in
                                                                    answer_rows(cases, f"{vn}|{mode}", det, tgt)})}
                    if vn == MAIN and mode == "offline" and arr[:, [0, 2]].sum():
                        sh, shw = [], []
                        for w in shifts:
                            q = [[sum(inside(t, aw) for t in e), am, sum(inside(t, cw) for t in e), cm]
                                 for e, (aw, am, cw, cm) in zip(E, w)]
                            q = np.array(q, float); h = q[:, 3] > 0
                            sh.append(q[:, 0].sum() - q[:, 2].sum() / q[:, 3].sum() * q[:, 1].sum())
                            shw.append((q[h, 0] - q[h, 2] / q[h, 3] * q[h, 1]).sum())
                        for nm, z, o in (("pooled", sh, pooled), ("within", shw, wi.sum())):
                            z = np.array(z)
                            row[f"shifted_{nm}"] = {"mean": round(float(z.mean()), 1), "ci95": ci(z),
                                                    "share_at_or_above_observed": round(float((z >= o).mean()), 4)}
                    rows.append(row)
                    print("A4", {k: v for k, v in row.items() if k != "variant"}, vn[:9], flush=True)
    dump("a4_control_weighting.json", {"exposure": exposure, "rows": rows, "shifts": N_SHIFT,
         "bootstrap": "participants, default_rng(2026), 100,000 draws",
         "note": "The within-recording excess leaves out recordings with no control window."})


def a6(cases):
    rows = []
    for vn in ("corrected_2s_after_filter", MAIN):
        for det in DETS:
            for tgt in (0.9, 0.7):
                vk = f"{vn}|realtime"
                full = answer_rows(cases, vk, det, tgt)
                past = answer_rows(cases, vk, det, tgt, "chains_past")
                A = Am = C = Cm = 0.0
                for c in cases:
                    v = c["v"][vk]
                    aw, cw = windows(c, v["dur"], v["ready_from_s"])
                    E = [e["t"] for e in v["events"] if e["det"] == det and e["tgt"] == tgt]
                    A += sum(inside(e, aw) for e in E); C += sum(inside(e, cw) for e in E)
                    Am += sum(b - a for a, b in aw) / 60; Cm += sum(b - a for a, b in cw) / 60
                rows.append({"variant": vn, "detector": det, "target": tgt,
                             "count_scale_whole_recording": match_test(full, np.random.default_rng(2026)),
                             "count_scale_past_only": match_test(past, np.random.default_rng(2026)),
                             "counts_changed": sum(a["count"] != b["count"] for a, b in zip(full, past)),
                             "warmup_excluded": {"answer_events": int(A), "control_events": int(C),
                                                 "answer_min": round(Am, 2), "control_min": round(Cm, 2),
                                                 "excess": round(A - C / Cm * Am, 1)},
                             "warmup_included": rate_row(cases, vk, det, tgt)})
                print("A6", rows[-1])
    dump("a6_past_only_counting.json", {"rows": rows})


if __name__ == "__main__":
    low_priority()
    D = json.loads((OUT / "twc_extract.json").read_text())
    cases = D["cases"]
    for f, a in ((a1, (D, cases)), (a2, (cases,)), (a3, (cases,)), (a4, (D, cases)), (a6, (cases,))):
        if len(sys.argv) < 3 or f.__name__ in sys.argv[2:]:
            f(*a)
