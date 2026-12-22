"""Exploratory, not registered: automatic sleep staging of TWC_USA with YASA.

Runs no detector and reads no detector output. It only stages each recording
in 30-s epochs, so that answer and control windows can be compared for how
much of them fell in wake (scripts/analyse_twc_staging.py does that).

YASA needs its own environment (it is not in requirements.txt):
    python -m venv venv_yasa && venv_yasa/Scripts/python -m pip install yasa
    venv_yasa/Scripts/python -E -P scripts/stage_twc.py
Writes results/twc_hypnograms.json.
"""
import json
import sys
import zipfile
from pathlib import Path

import mne
import numpy as np
import yasa

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dreamchannel.data.edf import read_edf  # noqa: E402

MATH_CODES = range(1, 21)
SCALE = {"uv": 1e-6, "µv": 1e-6, "mv": 1e-3, "v": 1.0}


def units(fobj):
    h = fobj.read(256)
    ns = int(h[252:256])
    b = fobj.read(ns * 256)
    lab = [b[i * 16:(i + 1) * 16].decode("latin1").strip() for i in range(ns)]
    dim = [b[96 * ns + i * 8:96 * ns + (i + 1) * 8].decode("latin1").strip().lower()
           for i in range(ns)]
    return dict(zip(lab, dim))


def pick(labels, *names):
    return next((n for n in names if n in labels), None)


def main():
    z = zipfile.ZipFile(ROOT / "data/raw/TWC_USA/inner/TWC_USA.zip")
    cases = sorted(n for n in z.namelist() if n.startswith("Data/PSG/") and n.endswith(".edf"))
    out = {"note": "Exploratory YASA staging; no detector was run.", "yasa": yasa.__version__,
           "epoch_s": 30, "cases": {}}
    for member in cases:
        with z.open(member) as f:
            dim = units(f)
        with z.open(member) as f:
            e = read_edf(f)
        labs = set(e.labels)
        fs_status = e.fs[e.labels.index("Status")]
        v = np.round(e.channel("Status")).astype(int)
        onsets = np.flatnonzero((v[1:] != v[:-1]) & (v[1:] > 0)) + 1
        if not any(v[i] in MATH_CODES for i in onsets):
            continue
        eeg = pick(labs, "C4", "C3")
        ref = pick(labs, "L-MSTD", "LMSTD")
        eog = pick(labs, "L-HEOG", "L-VEOG", "R-HEOG")
        emg = pick(labs, "EMG", "EMG1")
        fs = e.fs[e.labels.index(eeg)]
        assert all(e.fs[e.labels.index(c)] == fs for c in (ref, eog, emg))
        sc = lambda c: SCALE.get(dim[c], 1e-6)  # noqa: E731
        data = np.vstack([(e.channel(eeg) * sc(eeg) - e.channel(ref) * sc(ref)),
                          e.channel(eog) * sc(eog), e.channel(emg) * sc(emg)])
        raw = mne.io.RawArray(data, mne.create_info(["EEG", "EOG", "EMG"], fs,
                                                    ["eeg", "eog", "emg"]), verbose=False)
        ss = yasa.SleepStaging(raw, eeg_name="EEG", eog_name="EOG", emg_name="EMG")
        hyp = ss.predict()
        proba = hyp.proba if getattr(hyp, 'proba', None) is not None else ss.predict_proba()
        stages = [str(s) for s in (hyp.hypno if hasattr(hyp, "hypno") else hyp)]
        case = Path(member).stem
        out["cases"][case] = {
            "channels": {"eeg": f"{eeg}-{ref}", "eog": eog, "emg": emg}, "fs": fs,
            "dur_s": len(e.channel("Status")) / fs_status, "stages": stages,
            "p_wake": [round(float(p), 3) for p in proba["WAKE"].to_numpy()],
            "p_rem": [round(float(p), 3) for p in proba["REM"].to_numpy()]}
        print(case, f"{eeg}-{ref}", eog, emg, {s: stages.count(s) for s in set(stages)}, flush=True)
    (ROOT / "results/twc_hypnograms.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
