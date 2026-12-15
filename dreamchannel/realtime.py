"""Real-time (causal) variant of the preprocessing, for the reviewer's
question: does the false-alarm advantage survive a pipeline that could
actually run live?

Differences from the offline pipeline:
- Band-pass and velocity low-pass are forward-only (sosfilt), not zero-phase.
- Resampling keeps scipy's polyphase FIR, which looks ahead by a fixed
  0.2 s at both 256 Hz and 100 Hz input. That is a constant latency, not
  access to the future of the signal, and is reported as such.
- Normalisation is a running robust scale: 1.4826 x MAD over the most recent
  RUN_WINDOW_S of REM seen so far (REM history can span earlier REM
  periods), updated every UPDATE_S. Before WARMUP_S of REM history exists
  there is no scale and nothing can be detected; that warm-up time is left
  out of both false alarms and REM hours.
- Scored REM stands in for live REM detection. A live stager would make
  errors; that is a separate, still-open limitation.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

FS = 50
RUN_WINDOW_S = 15 * 60
UPDATE_S = 30
WARMUP_S = 120
MAD_K = 1.4826


def causal_bandpass(x: np.ndarray, fs: float, band=(0.3, 15.0)) -> np.ndarray:
    sos = signal.butter(2, band, btype="band", fs=fs, output="sos")
    return signal.sosfilt(sos, x)


def causal_velocity(x: np.ndarray, fs: int = FS) -> np.ndarray:
    sos = signal.butter(2, 8.0, fs=fs, output="sos")
    y = signal.sosfilt(sos, x)
    return np.diff(y, prepend=y[0]) * fs  # backward difference


def _mad(a: np.ndarray) -> float:
    return float(np.median(np.abs(a - np.median(a))) * MAD_K) or 1.0


def running_scales(x: np.ndarray, rem_mask: np.ndarray, fs: int = FS):
    """Per-sample trace scale and velocity scale from trailing REM history.

    Returns (sx, sv, ready). sx, sv are step functions updated every
    UPDATE_S; ready is False until WARMUP_S of REM history has been seen.
    At time t only samples before t are used.
    """
    n = len(x)
    sx = np.full(n, np.nan)
    sv = np.full(n, np.nan)
    rem_idx = np.flatnonzero(rem_mask)
    step = UPDATE_S * fs
    win, warm = RUN_WINDOW_S * fs, WARMUP_S * fs
    for t0 in range(0, n, step):
        hist = rem_idx[np.searchsorted(rem_idx, 0):np.searchsorted(rem_idx, t0)]
        if len(hist) < warm:
            continue
        hist = hist[-win:]
        h = x[hist]
        s1 = _mad(h)
        # velocity scale on the normalised history, computed causally on the
        # contiguous REM history (gaps between REM periods are joined; the
        # few junction samples do not move a median).
        s2 = _mad(causal_velocity(h / s1, fs))
        sx[t0:t0 + step] = s1
        sv[t0:t0 + step] = s2
    ready = np.isfinite(sx)
    return sx, sv, ready


class SegNorm:
    """Norm-like object for one segment: the trace is already divided by the
    running scale, so x is 1; v is the per-sample velocity scale."""

    def __init__(self, sv_seg: np.ndarray):
        self.x = 1.0
        self.v = sv_seg
