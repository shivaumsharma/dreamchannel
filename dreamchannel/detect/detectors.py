"""Three baseline detectors for deliberate horizontal eye signals of 2 or more
left-right cycles (4 or more alternating saccades).

All work on a band-passed horizontal trace at 50 Hz, normalised per recording
by a robust scale. Each returns a per-sample score; `events` turns scores into
detections at a threshold. None relies on peak height alone, because 23 of 79
TWC_USA prompt pages clip at the recording limit.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

FS = 50
MIN_SACCADES = 4             # 2 full LR cycles
GAP_S = (0.15, 1.5)          # allowed time between alternating saccades


def robust_scale(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    return float(np.median(np.abs(x - np.median(x))) * 1.4826) or 1.0


def velocity(x: np.ndarray, fs: int = FS) -> np.ndarray:
    sos = signal.butter(2, 8.0, fs=fs, output="sos")
    return np.gradient(signal.sosfiltfilt(sos, x)) * fs


class Norm:
    """Per-recording robust scales, computed on that recording's REM only."""

    def __init__(self, rem_trace: np.ndarray):
        self.x = robust_scale(rem_trace)
        self.v = robust_scale(velocity(rem_trace / self.x))


class SaccadeChain:
    """Timing rule. For each height h on a grid (robust velocity units), keep
    velocity peaks above h and look for 4 that alternate in sign with
    plausible gaps. A spot's score is the largest h at which such a chain
    still exists. Height enters only relative to the recording."""

    name = "saccade_chain"
    GRID = np.arange(1.5, 80.01, 0.25)  # wide: large signals must not tie at the cap

    def __init__(self, causal: bool = False):
        self.causal = causal  # True: forward-only velocity (dreamchannel.realtime)

    def fit(self, *_):
        return self

    @staticmethod
    def _chain_ends(peaks, sgn):
        ends, run = [], [0]
        for i in range(1, len(peaks)):
            gap = (peaks[i] - peaks[run[-1]]) / FS
            if sgn[i] != sgn[run[-1]] and GAP_S[0] <= gap <= GAP_S[1]:
                run.append(i)
            elif sgn[i] == sgn[run[-1]] and gap < GAP_S[0]:
                run[-1] = i  # same saccade split in two peaks
            else:
                run = [i]
            if len(run) >= MIN_SACCADES:
                ends.append(peaks[run[-1]])
        return ends

    def score(self, x: np.ndarray, norm: "Norm") -> np.ndarray:
        if self.causal:
            from ..realtime import causal_velocity
            v = causal_velocity(x / norm.x) / norm.v
        else:
            v = velocity(x / norm.x) / norm.v
        peaks, props = signal.find_peaks(np.abs(v), height=self.GRID[0],
                                         distance=int(0.1 * FS))
        out = np.zeros(len(x))
        if len(peaks) < MIN_SACCADES:
            return out
        sgn, mag = np.sign(v[peaks]), props["peak_heights"]
        for h in self.GRID:
            keep = mag >= h
            if keep.sum() < MIN_SACCADES:
                break
            for p in self._chain_ends(peaks[keep], sgn[keep]):
                out[p] = h  # grid is ascending, so this ends at the max
        return out


class TemplateMatch:
    """Shape rule: normalised cross-correlation with band-passed square waves
    of 2 cycles at several periods, gated by local energy so flat noise
    cannot score. Fully amplitude-invariant apart from the gate."""

    name = "template"
    PERIODS_S = (0.6, 0.9, 1.2, 1.6, 2.0)

    def __init__(self, causal: bool = False):
        from .synth import bandpass
        self.causal = causal  # True: templates filtered forward-only, like the data
        self.templates = []
        for p in self.PERIODS_S:
            half = int(p * FS / 2)
            sq = np.concatenate([np.zeros(FS // 2)]
                                + [np.ones(half), -np.ones(half)] * 2
                                + [np.zeros(FS // 2)])
            t = bandpass(sq, causal=causal)
            self.templates.append((t - t.mean()) / np.linalg.norm(t - t.mean()))

    def fit(self, *_):
        return self

    def score(self, x: np.ndarray, norm: "Norm") -> np.ndarray:
        z = x / norm.x
        best = np.zeros(len(x))
        for t in self.templates:
            n = len(t)
            if len(z) < n:
                continue
            w = np.lib.stride_tricks.sliding_window_view(z, n)
            wc = w - w.mean(axis=1, keepdims=True)
            norm = np.linalg.norm(wc, axis=1)
            ncc = (wc @ t) / np.maximum(norm, 1e-9)
            rms = norm / np.sqrt(n)
            ncc = np.where(rms > 1.5, ncc, 0.0)  # energy gate (robust units)
            c = np.zeros(len(x))
            c[n // 2:n // 2 + len(ncc)] = ncc
            best = np.maximum(best, c)
        return best


class SmallCNN:
    """Learned shape: a small 1D CNN on 4 s windows of the normalised trace,
    trained on synthetic signals injected into REM from TRAINING nights."""

    name = "cnn"
    WIN = 4 * FS
    STRIDE = FS // 2

    def __init__(self, seed: int = 0, epochs: int = 6):
        import torch
        torch.manual_seed(seed)
        nn = torch.nn
        self.torch = torch
        self.epochs = epochs
        self.net = nn.Sequential(
            nn.Conv1d(2, 16, 9, padding=4), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(16, 32, 9, padding=4), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 32, 9, padding=4), nn.ReLU(),
            nn.AdaptiveMaxPool1d(1), nn.Flatten(), nn.Linear(32, 1))

    def _inputs(self, w: np.ndarray):
        # channel 0: trace; channel 1: velocity. Both already in robust units.
        v = np.gradient(w, axis=-1) * FS / 10.0
        return np.stack([w, v], axis=1).astype(np.float32)

    def fit(self, X: np.ndarray, y: np.ndarray):
        torch = self.torch
        Xt = torch.from_numpy(self._inputs(np.clip(X, -20, 20)))
        yt = torch.from_numpy(y.astype(np.float32))
        opt = torch.optim.Adam(self.net.parameters(), lr=1e-3)
        lossf = torch.nn.BCEWithLogitsLoss()
        g = torch.Generator().manual_seed(0)
        self.net.train()
        for _ in range(self.epochs):
            for idx in torch.randperm(len(Xt), generator=g).split(128):
                opt.zero_grad()
                loss = lossf(self.net(Xt[idx]).squeeze(1), yt[idx])
                loss.backward()
                opt.step()
        self.net.eval()
        return self

    def score(self, x: np.ndarray, norm: "Norm") -> np.ndarray:
        torch = self.torch
        z = np.clip(x / norm.x, -20, 20)
        out = np.full(len(x), -np.inf)
        if len(z) < self.WIN:
            return out
        w = np.lib.stride_tricks.sliding_window_view(z, self.WIN)[::self.STRIDE]
        with torch.no_grad():
            # raw logits: sigmoid saturates at 1.0 in float32 and creates ties
            p = self.net(torch.from_numpy(self._inputs(w))).squeeze(1).numpy()
        for i, s in enumerate(p):
            c = i * self.STRIDE + self.WIN - FS // 2  # score near window end
            out[c] = max(out[c], s)
        return out


def events(score: np.ndarray, thr: float, refractory_s: float = 3.0):
    """Times (s) where score >= thr, merging hits within refractory_s."""
    idx = np.flatnonzero(score >= thr)
    ev, last = [], -1e9
    for i in idx:
        t = i / FS
        if t - last > refractory_s:
            ev.append(t)
        last = t
    return ev
