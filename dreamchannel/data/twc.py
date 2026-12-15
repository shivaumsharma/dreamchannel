"""Cut blind labelling pages from TWC_USA (Konkoly 2021, US team).

Design (v2, after review):
- Prompts come in bursts (89 of 107 gaps are under 50 s), so per-prompt
  windows overlapped and showed the same signal several times. Instead,
  prompt-time intervals are merged into segments and tiled into
  NON-overlapping pages, so every second of recording is labelled once.
- A segment runs from LEAD_S before its first prompt (to catch the
  lucidity signal that usually came before prompting) to TAIL_S after its
  last prompt, cut off at the end of the recording.
- Each page shows a CORE of up to 50 s to label, plus CTX_S of grey context
  each side. Context after the core is shown only for full 50 s cores, so a
  page that stops early looks the same whether the recording ended or not.
- Control pages come from time outside every prompt segment, with a 10 s
  margin (so at least 50 s after and 70 s before any prompt), and copy their
  core lengths from the prompt pages' own lengths. So page length tells the
  rater nothing about whether a page holds prompts (that was the v1 leak).
- Nothing identifying (case, prompt times, problems) is shown. The key file
  holds it, plus `seen_by_dev` for pages the developer saw while testing.
"""
from __future__ import annotations

import zipfile

import numpy as np
from scipy import signal

from .edf import read_edf

OUT_FS = 50          # LRLR is ~1-2 Hz; 50 Hz keeps shape, keeps the file small
PAGE_S = 50.0        # labelled core per page
CTX_S = 5.0          # grey context shown each side
LEAD_S = 60.0        # before the first prompt of a segment
TAIL_S = 40.0        # after the last prompt of a segment
MIN_CORE_S = 5.0
CONTROL_CLEAR_S = 60.0
MATH_CODES = range(1, 21)
WANT = ["Status", "R-HEOG", "L-HEOG", "L-VEOG", "T-VEOG", "B-VEOG", "EMG", "EMG1"]

# Pages the developer saw while testing viewer v1: (case, prompt time). v1
# showed [t - 10 s, t + 40 s] around each.
SEEN_V1 = [("case27_sub119", 1529.022), ("case15_sub108", 1521.615)]
# v2 pages the developer saw while testing: (case, core start in s).
SEEN_V2 = [("case24_sub116", 332.63), ("case20_sub111", 33.36)]  # p003; p000 via user screenshot


def status_onsets(status: np.ndarray, fs: float):
    """(sample index, code) for every nonzero step in the Status channel."""
    v = np.round(status).astype(int)
    idx = np.flatnonzero((v[1:] != v[:-1]) & (v[1:] > 0)) + 1
    return [(int(i), int(v[i])) for i in idx]


def _prep(x: np.ndarray, fs: float, band=(0.3, 15.0), causal: bool = False) -> np.ndarray:
    sos = signal.butter(2, band, btype="band", fs=fs, output="sos")
    y = signal.sosfilt(sos, x) if causal else signal.sosfiltfilt(sos, x)
    return signal.resample_poly(y, OUT_FS, int(fs))


def clip_mask(x: np.ndarray, lo: float, hi: float, fs: float) -> np.ndarray:
    """Raw samples at the recordable limit, downsampled to OUT_FS (any-of)."""
    tol = (hi - lo) * 1e-4
    m = (x <= lo + tol) | (x >= hi - tol)
    step = int(fs) // OUT_FS
    n = len(m) // step
    return m[: n * step].reshape(n, step).any(axis=1)


def load_case(z: zipfile.ZipFile, member: str, causal: bool = False):
    with z.open(member) as f:
        e = read_edf(f, want=WANT)
    fs = e.fs[e.labels.index("Status")]
    labs = set(e.labels)
    if {"L-HEOG", "R-HEOG"} <= labs:
        heog, montage = e.channel("L-HEOG") - e.channel("R-HEOG"), "bipolar"
        clip = (clip_mask(e.channel("L-HEOG"), *e.phys_range["L-HEOG"], fs)
                | clip_mask(e.channel("R-HEOG"), *e.phys_range["R-HEOG"], fs))
    else:
        heog, montage = e.channel("R-HEOG"), "R-HEOG"
        clip = clip_mask(heog, *e.phys_range["R-HEOG"], fs)
    if {"T-VEOG", "B-VEOG"} <= labs:
        veog = e.channel("T-VEOG") - e.channel("B-VEOG")
    else:
        veog = e.channel("L-VEOG") if "L-VEOG" in labs else np.zeros_like(heog)
    emg_lab = next((c for c in ("EMG", "EMG1") if c in labs), None)
    emg = e.channel(emg_lab) if emg_lab else np.zeros_like(heog)
    traces = {"heog": _prep(heog, fs, causal=causal), "veog": _prep(veog, fs, causal=causal),
              "emg": _prep(emg, fs, band=(10.0, OUT_FS / 2 - 1))}
    n = min(len(v) for v in traces.values())
    traces = {k: v[:n] for k, v in traces.items()}
    prompts = [(i / fs, c) for i, c in status_onsets(e.channel("Status"), fs)
               if c in MATH_CODES]
    return traces, clip[:n], prompts, montage, n / OUT_FS


def segments(prompt_times, dur):
    """Merge [t-10, t+TAIL] intervals; extend each merged start by LEAD."""
    iv = sorted((max(0.0, t - 10.0), min(dur, t + TAIL_S)) for t in prompt_times)
    merged = []
    for a, b in iv:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    out = []
    for a, b in merged:
        a = max(0.0, a - (LEAD_S - 10.0))
        if out and a < out[-1][1]:  # lead ran into previous segment
            a = out[-1][1]
        out.append((a, b))
    return out


def tile(seg_start, seg_end):
    """Non-overlapping pages of up to PAGE_S; drops a tail under MIN_CORE_S."""
    pages, s = [], seg_start
    while seg_end - s >= MIN_CORE_S:
        core = min(PAGE_S, seg_end - s)
        pages.append((s, core))
        s += core
    return pages


def render(traces, start_s, core_s, dur):
    """Fixed-length arrays: CTX before, core, CTX after (only if core is full)."""
    total = int((PAGE_S + 2 * CTX_S) * OUT_FS)
    a = int(round((start_s - CTX_S) * OUT_FS))
    show_to = start_s + core_s + (CTX_S if core_s >= PAGE_S else 0.0)
    b = int(round(min(show_to, dur) * OUT_FS))
    out = {}
    for k, v in traces.items():
        w = np.full(total, np.nan)
        lo, hi = max(a, 0), min(b, len(v), a + total)  # rounding can add 1
        if hi > lo:
            w[lo - a:hi - a] = v[lo:hi]
        out[k] = w
    return out


def _jsonable(v: np.ndarray):
    return [None if np.isnan(x) else round(float(x), 1) for x in v]


def build_pages(zip_path: str, control_frac: float = 0.25, seed: int = 0):
    """Return (pages, key, clip_stats). Pages carry only opaque IDs and traces."""
    rng = np.random.default_rng(seed)
    z = zipfile.ZipFile(zip_path)
    members = sorted(m for m in z.namelist() if m.endswith(".edf"))
    prompt_items, cases = [], {}
    for m in members:
        case = m.split("/")[-1].removesuffix(".edf")
        traces, clip, prompts, montage, dur = load_case(z, m)
        times = [t for t, _ in prompts]
        segs = segments(times, dur)
        cases[case] = (traces, clip, times, segs, montage, dur)
        for s0, s1 in segs:
            for ps, core in tile(s0, s1):
                inside = [(t, c) for t, c in prompts if ps <= t < ps + core]
                seen = (any(c2 == case and ps < t + 40 and t - 10 < ps + core
                            for c2, t in SEEN_V1)
                        or any(c2 == case and abs(ps - s2) < 0.01
                               for c2, s2 in SEEN_V2))
                prompt_items.append((case, ps, core, {
                    "kind": "prompt_segment", "n_prompts": len(inside),
                    "prompt_times": ";".join(f"{t:.2f}" for t, _ in inside),
                    "codes": ";".join(str(c) for _, c in inside),
                    "seen_by_dev": seen,
                    "at_recording_end": ps + core >= dur - 0.5}))

    # Controls: copy core lengths from prompt pages, keep clear of prompts.
    core_pool = [core for _, _, core, _ in prompt_items]
    n_ctrl = int(round(len(prompt_items) * control_frac / (1 - control_frac)))
    ctrl_items, used, tries = [], {c: [] for c in cases}, 0
    names = list(cases)
    while len(ctrl_items) < n_ctrl and tries < 100_000:
        tries += 1
        case = names[rng.integers(len(names))]
        traces, clip, times, segs, montage, dur = cases[case]
        core = float(core_pool[rng.integers(len(core_pool))])
        lo, hi = CTX_S, dur - core - CTX_S
        if hi <= lo:
            continue
        ps = float(rng.uniform(lo, hi))
        a, b = ps - CTX_S, ps + core + CTX_S
        if any(abs(t - x) < CONTROL_CLEAR_S for t in times for x in (a, b)) \
                or any(a < s1 + 10 and s0 - 10 < b for s0, s1 in segs) \
                or any(a < u1 and u0 < b for u0, u1 in used[case]):
            continue
        used[case].append((a, b))
        ctrl_items.append((case, ps, core, {
            "kind": "control", "n_prompts": 0, "prompt_times": "", "codes": "",
            "seen_by_dev": False, "at_recording_end": False}))

    items = prompt_items + ctrl_items
    order = rng.permutation(len(items))
    pages, key = [], []
    clip_stats = {"prompt_segment": [0, 0], "control": [0, 0]}
    for k, i in enumerate(order):
        case, ps, core, meta = items[i]
        traces, clip, times, segs, montage, dur = cases[case]
        pid = f"p{k:03d}"
        pages.append({"id": pid, **{c: _jsonable(v) for c, v in
                                    render(traces, ps, core, dur).items()}})
        a, b = int(ps * OUT_FS), int((ps + core) * OUT_FS)
        clipped = bool(clip[a:b].any())
        clip_stats[meta["kind"]][0] += clipped
        clip_stats[meta["kind"]][1] += 1
        key.append({"id": pid, "case": case, "core_start_s": round(ps, 2),
                    "core_s": round(core, 2), "montage": montage,
                    "heog_clips_in_core": clipped, **meta})
    return pages, key, clip_stats
