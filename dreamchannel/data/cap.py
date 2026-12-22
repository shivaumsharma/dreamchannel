"""CAP Sleep Database (PhysioNet capslpdb 1.0.0, ODC-BY 1.0, doi:10.13026/C2VC79).

One clinical lab (Parma), narcolepsy, RBD and healthy controls. Stages are
R&K in 30 s epochs from the RemLogic export (<id>.txt), one row per epoch with
a wall-clock time. Each epoch is placed by its own time relative to the EDF
start, so missing epochs leave gaps instead of shifting the rest. Stages come
from the Event column (SLEEP-S0..S4, SLEEP-REM, SLEEP-MT); S3 and S4 are
merged into N3, MT is movement time, never REM.

Horizontal EOG is LOC minus ROC, the same sign as HMC (E1-M2 minus E2-M2,
E1 = left eye) and TWC_USA (L-HEOG minus R-HEOG). Montages differ by record,
so the derivation is listed per record below, not guessed from names.
These nights contain no deliberate signals, so every event is negative.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import signal

from .edf import read_edf

OUT_FS = 50
MIN_RUN_S = 60.0

GROUPS = {
    "narcolepsy": [f"narco{i}" for i in range(1, 6)],
    "rbd": [f"rbd{i}" for i in range(1, 23) if i != 11],
    "control_bipolar": ["n1", "n2", "n3", "n5", "n10", "n11"],
    "control_referential": ["n4", "n6", "n7", "n8", "n9", "n12", "n13", "n14", "n15"],
}
PRIMARY = ["narcolepsy", "rbd", "control_bipolar"]
EXCLUDED = {"n16": "no EOG channel",
            "rbd11": "EDF byte-identical to rbd10 (same SHA-256); night counted once as rbd10"}

# (left, right): trace = left - right. A single name means a bipolar ROC-LOC
# channel, negated to give LOC - ROC.
_REFERENTIAL = {
    "n4": ("EOG sin", "EOG dx"),
    "n6": ("LOC-A1", "ROC-A2"), "n7": ("LOC-A1", "ROC-A2"), "n9": ("LOC-A1", "ROC-A2"),
    "n8": ("EOG-L", "EOG-R"), "n15": ("EOG-L", "EOG-R"),
    "n12": ("LOC / A2", "ROC / A1"),
    "n13": ("LOC", "ROC"), "n14": ("LOC", "ROC"),
}
STAGE = {"SLEEP-S0": "W", "SLEEP-S1": "N1", "SLEEP-S2": "N2", "SLEEP-S3": "N3",
         "SLEEP-S4": "N3", "SLEEP-REM": "R", "SLEEP-MT": "MT", "SLEEP-UNSCORED": "unscored"}


def group_of(rid: str) -> str:
    return next(g for g, ids in GROUPS.items() if rid in ids)


def eog_channels(rid: str):
    """('bipolar', 'ROC-LOC') or ('referential', (left, right))."""
    if rid in EXCLUDED:
        raise ValueError(f"{rid} is excluded: {EXCLUDED[rid]}")
    if rid in _REFERENTIAL:
        return "referential", _REFERENTIAL[rid]
    return "bipolar", "ROC-LOC"


def _clock(t: str) -> int:
    h, m, s = (int(v) for v in t.strip().replace(".", ":").split(":"))
    return h * 3600 + m * 60 + s


def edf_start_s(header: bytes) -> int:
    """Start time of day in seconds from a raw EDF header."""
    return _clock(header[176:184].decode("latin-1"))


def hypnogram(txt: Path, start_s: int, dur_s: float):
    """[(start_s, end_s, stage)] relative to the EDF start, inside the recording."""
    lines = Path(txt).read_text(encoding="latin-1").splitlines()
    k = next(i for i, l in enumerate(lines) if l.startswith("Sleep Stage"))
    head = [c.replace(" ", "") for c in lines[k].split("\t")]
    it, ie, idur = head.index("Time[hh:mm:ss]"), head.index("Event"), head.index("Duration[s]")
    out = []
    for l in lines[k + 1:]:
        r = l.split("\t")
        if len(r) <= max(it, ie, idur) or r[ie] not in STAGE:
            continue
        a = (_clock(r[it]) - start_s) % 86400
        if a > dur_s + 3600:  # clock time just before the EDF start
            a -= 86400
        b = a + float(r[idur])
        a, b = max(a, 0.0), min(b, dur_s)
        if b > a:
            out.append((float(a), float(b), STAGE[r[ie]]))
    return sorted(out)


def rem_runs(ep, n_samples: int, min_run_s: float = MIN_RUN_S):
    """Back-to-back REM epochs merged; runs shorter than min_run_s dropped."""
    runs = []
    for a, b, s in ep:
        if s != "R":
            continue
        if runs and abs(runs[-1][1] - a) < 1e-6:
            runs[-1][1] = b
        else:
            runs.append([a, b])
    return [slice(int(a * OUT_FS), min(int(b * OUT_FS), n_samples))
            for a, b in runs if b - a >= min_run_s]


def units(header: bytes) -> dict[str, str]:
    """Physical dimension per channel label from a full raw EDF header."""
    ns = int(header[252:256])
    b = header[256:256 * (ns + 1)]
    lab = [b[i * 16:(i + 1) * 16].decode("latin-1").strip() for i in range(ns)]
    dim = [b[96 * ns + i * 8:96 * ns + (i + 1) * 8].decode("latin-1").strip() for i in range(ns)]
    return dict(zip(lab, dim))


_SCALE = {"uV": 1.0, "mV": 1000.0, "": 1.0}  # to microvolts; blank in n13/n14 (uV-sized)


def heog(e, rid: str, dims: dict[str, str] | None = None):
    """LOC - ROC trace in microvolts and its sampling rate."""
    kind, ch = eog_channels(rid)
    sc = (lambda c: _SCALE[dims[c]]) if dims else (lambda c: 1.0)
    if kind == "bipolar":
        return -e.channel(ch) * sc(ch), e.fs[e.labels.index(ch)]
    left, right = ch
    fl, fr = e.fs[e.labels.index(left)], e.fs[e.labels.index(right)]
    if fl != fr:
        raise ValueError(f"{rid}: EOG rates differ ({fl}, {fr})")
    return e.channel(left) * sc(left) - e.channel(right) * sc(right), fl


def load_night(edf: Path, txt: Path, rid: str, causal: bool = False):
    """Returns (LOC-ROC at 50 Hz band-passed, REM runs as slices, stage epochs).
    Same filter and rate as the HMC and Sleep-EDF loaders."""
    kind, ch = eog_channels(rid)
    want = [ch] if kind == "bipolar" else list(ch)
    with open(edf, "rb") as f:
        h = f.read(256)
        start = edf_start_s(h)
        dims = units(h + f.read(int(h[252:256]) * 256))
        f.seek(0)
        e = read_edf(f, want=want)
    x, fs = heog(e, rid, dims)
    dur = len(x) / fs
    sos = signal.butter(2, (0.3, 15.0), btype="band", fs=fs, output="sos")
    x = signal.sosfilt(sos, x) if causal else signal.sosfiltfilt(sos, x)
    g = np.gcd(OUT_FS, int(fs))
    x = signal.resample_poly(x, OUT_FS // g, int(fs) // g)
    ep = hypnogram(txt, start, dur)
    return x, rem_runs(ep, len(x)), ep


def clip_fraction(edf: Path, rid: str) -> float:
    """Largest share of raw samples at the recordable limit, over the EOG channels used."""
    kind, ch = eog_channels(rid)
    chs = [ch] if kind == "bipolar" else list(ch)
    with open(edf, "rb") as f:
        e = read_edf(f, want=chs)
    out = 0.0
    for c in chs:
        lo, hi = e.phys_range[c]
        x, tol = e.channel(c), (hi - lo) * 1e-4
        out = max(out, float(np.mean((x <= lo + tol) | (x >= hi - tol))))
    return out
