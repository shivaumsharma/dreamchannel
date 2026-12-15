"""Step 2 diagnostic (v2 plan): mimic TWC_USA recording conditions on HMC.
TWC_USA is mostly monopolar (R-HEOG vs mastoid) and is normalised over the
whole recording (wake included). HMC stores E1-M2 and E2-M2 separately, so
both conditions can be reproduced on HMC without touching TWC_USA.
Conditions x injected real-shape signals (Malta) at real microvolt size;
monopolar gets half the bipolar amplitude. Frozen v1 detectors, 90% thresholds.
Writes results/montage_diagnostic.json. Diagnostic only.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy import signal
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from audit_fa import detectors  # noqa: E402
from dreamchannel.data.edf import read_edf  # noqa: E402
from dreamchannel.data.hmc import OUT_FS, rem_intervals, MIN_RUN_S  # noqa: E402
from dreamchannel.data.malta import cached_shapes  # noqa: E402
from dreamchannel.detect.detectors import FS, Norm, events  # noqa: E402
from dreamchannel.detect.synth import inject, set_real_shapes  # noqa: E402

N = 240


def prep(x, fs):
    sos = signal.butter(2, (0.3, 15.0), btype="band", fs=fs, output="sos")
    x = signal.sosfiltfilt(sos, x)
    g = np.gcd(OUT_FS, int(fs))
    return signal.resample_poly(x, OUT_FS // g, int(fs) // g)


def main():
    sh, _, gains = cached_shapes(ROOT / "data/raw/MaltaEOG/x/DATASET", ROOT / "data/derived/malta_shapes.npz")
    set_real_shapes(sh)
    thr = {(r["detector"], r["synthetic_sens_target"]): r["threshold"]
           for r in json.loads((ROOT / "results/fa_benchmark_hmc.json").read_text())["results"]}
    dets = detectors()
    d = ROOT / "data/raw/HMC"
    ids = [l.strip() for l in open(d / "picked.txt") if l.strip()][8:]
    nights = []
    for sid in ids:
        with open(d / f"{sid}.edf", "rb") as f:
            e = read_edf(f, want=None)
        e1 = next(l for l in e.labels if "E1" in l); e2 = next(l for l in e.labels if "E2" in l)
        fs = e.fs[e.labels.index(e1)]
        bip, mono = prep(e.channel(e1) - e.channel(e2), fs), prep(e.channel(e2), fs)
        runs = [slice(int(a * FS), int(b * FS)) for a, b in rem_intervals(d / f"{sid}_sleepscoring.txt") if b - a >= MIN_RUN_S]
        nights.append((sid, bip, mono, runs))
        print("loaded", sid, flush=True)
    out = {}
    for cond in ("bipolar_REMnorm", "bipolar_wholenorm", "mono_REMnorm", "mono_wholenorm"):
        rng = np.random.default_rng(11)
        hits = {n: 0 for n in dets}; fa = {n: 0 for n in dets}; total = 0; rem_h = 0.0
        norms = []
        for sid, bip, mono, runs in nights:
            x = mono if cond.startswith("mono") else bip
            rem = np.concatenate([x[r] for r in runs])
            nm = Norm(rem) if cond.endswith("REMnorm") else Norm(x)
            norms.append((x, runs, nm))
            for name, det in dets.items():  # false alarms in REM under this condition
                fa[name] += sum(len(events(det.score(x[r], nm), thr[(name, 0.9)])) for r in runs)
            rem_h += len(rem) / FS / 3600
        for k in range(N):
            x, runs, nm = norms[rng.integers(len(norms))]
            r = runs[rng.integers(len(runs))]; seg = x[r]
            if len(seg) < 30 * FS:
                continue
            a = int(rng.integers(0, len(seg) - 30 * FS)); bg = seg[a:a + 30 * FS]
            amp = float(rng.choice(list(gains.values()))) * rng.uniform(10, 25)
            if cond.startswith("mono"):
                amp /= 2
            y, on, off = inject(bg, rng, amp, int(rng.integers(2, 5)), family="real")
            total += 1
            for name, det in dets.items():
                sc = det.score(y, nm)[int(on * FS):min(len(y), int((off + 1) * FS))]
                hits[name] += sc.max() >= thr[(name, 0.9)]
        out[cond] = {"n": total, "sens": {k: round(v / total, 3) for k, v in hits.items()},
                     "fa_per_h": {k: round(v / rem_h, 2) for k, v in fa.items()}, "rem_h": round(rem_h, 2)}
        print(cond, out[cond], flush=True)
    out["note"] = "HMC only; real-shape (Malta) injections; diagnostic of TWC-like conditions, not a result on TWC"
    (ROOT / "results/montage_diagnostic.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
