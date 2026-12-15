"""Minimal EDF reader: enough for TWC_USA, with no MNE dependency.

Reads from any binary file object (a file on disk or a member of a zip), so
the 1.5 GB archive never needs extracting.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class EDF:
    labels: list[str]
    fs: list[float]
    record_s: float
    n_records: int
    signals: dict[str, np.ndarray]  # physical units (uV), only channels asked for
    phys_range: dict[str, tuple[float, float]]  # recordable min/max: clipping limits

    def channel(self, label: str) -> np.ndarray:
        return self.signals[label]


def read_edf(fobj, want: list[str] | None = None) -> EDF:
    """Read an EDF. `want` limits which channels are decoded (None = all)."""
    h = fobj.read(256)
    ns = int(h[252:256])
    n_records = int(h[236:244])
    record_s = float(h[244:252])
    b = fobj.read(ns * 256)

    def field(offset, width, i):
        o = offset * ns + i * width
        return b[o:o + width].decode("latin1").strip()

    labels = [field(0, 16, i) for i in range(ns)]
    pmin = np.array([float(field(104, 8, i)) for i in range(ns)])
    pmax = np.array([float(field(112, 8, i)) for i in range(ns)])
    dmin = np.array([int(field(120, 8, i)) for i in range(ns)])
    dmax = np.array([int(field(128, 8, i)) for i in range(ns)])
    nsamp = [int(field(216, 8, i)) for i in range(ns)]
    rec = sum(nsamp)

    raw = np.frombuffer(fobj.read(), dtype="<i2")
    n_full = len(raw) // rec  # tolerate a truncated last record
    raw = raw[: n_full * rec].reshape(n_full, rec)

    signals, ranges = {}, {}
    offs = np.cumsum([0] + nsamp)
    for i, lab in enumerate(labels):
        if want is not None and lab not in want:
            continue
        d = raw[:, offs[i]:offs[i + 1]].ravel().astype(np.float64)
        gain = (pmax[i] - pmin[i]) / (dmax[i] - dmin[i])
        signals[lab] = (d - dmin[i]) * gain + pmin[i]
        ranges[lab] = (float(pmin[i]), float(pmax[i]))
    return EDF(labels, [n / record_s for n in nsamp], record_s, n_full,
               signals, ranges)
