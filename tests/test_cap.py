import numpy as np
import pytest

from dreamchannel.data import cap
from dreamchannel.data.edf import read_edf


def write_edf(path, channels, fs, dims=None, start="22.00.00", pmin=-500.0, pmax=500.0):
    """Tiny EDF on disk: one-second records, one rate for all channels."""
    labels = list(channels)
    dims = dims or {k: "uV" for k in labels}
    ns, n_rec = len(labels), len(next(iter(channels.values()))) // fs

    def pad(s, w):
        return str(s).ljust(w)[:w].encode("latin1")

    h = (pad(0, 8) + pad("", 80) + pad("", 80) + pad("01.01.09", 8) + pad(start, 8)
         + pad(256 * (ns + 1), 8) + pad("", 44) + pad(n_rec, 8) + pad(1, 8) + pad(ns, 4))
    for vals, w in [(labels, 16), ([""] * ns, 80), ([dims[k] for k in labels], 8),
                    ([pmin] * ns, 8), ([pmax] * ns, 8), ([-32768] * ns, 8),
                    ([32767] * ns, 8), ([""] * ns, 80), ([fs] * ns, 8), ([""] * ns, 32)]:
        h += b"".join(pad(v, w) for v in vals)
    gain = (pmax - pmin) / 65535
    dig = {k: np.clip(np.round((v - pmin) / gain - 32768), -32768, 32767).astype("<i2")
           for k, v in channels.items()}
    body = b"".join(dig[k][r * fs:(r + 1) * fs].tobytes() for r in range(n_rec) for k in labels)
    path.write_bytes(h + body)


HEAD_A = "Sleep Stage\tPosition\tTime [hh:mm:ss]\tEvent\tDuration[s]\tLocation"
HEAD_B = "Sleep Stage\tTime [hh:mm:ss]\tEvent\tDuration [s]\tLocation"


def write_hyp(path, rows, head=HEAD_A):
    pre = "RemLogic Event Export\nPatient:\tX\n\nEvents Included:\nSLEEP-REM\n\n"
    lines = []
    for stage, t, ev in rows:
        mid = "Unknown Position\t" if head == HEAD_A else ""
        lines.append(f"{stage}\t{mid}{t}\t{ev}\t30\tROC-LOC")
    path.write_text(pre + head + "\n" + "\n".join(lines) + "\n", encoding="latin-1")


def test_groups_and_exclusions():
    g = cap.GROUPS
    assert [len(g[k]) for k in ("narcolepsy", "rbd", "control_bipolar", "control_referential")] == [5, 21, 6, 9]
    ids = [r for v in g.values() for r in v]
    assert len(ids) == len(set(ids)) == 41
    assert "rbd11" not in ids and "n16" not in ids and "rbd10" in ids
    assert cap.PRIMARY == ["narcolepsy", "rbd", "control_bipolar"]
    with pytest.raises(ValueError):
        cap.eog_channels("n16")
    assert cap.eog_channels("rbd1") == ("bipolar", "ROC-LOC")
    assert cap.eog_channels("n6") == ("referential", ("LOC-A1", "ROC-A2"))
    assert all(cap.eog_channels(r)[0] == "bipolar" for r in g["narcolepsy"] + g["rbd"] + g["control_bipolar"])


@pytest.mark.parametrize("head", [HEAD_A, HEAD_B])
def test_hypnogram_places_each_epoch_by_clock(tmp_path, head):
    rows = [("W", "21:59:30", "SLEEP-S0"),      # 30 s before the EDF start: dropped
            ("W", "22:00:00", "SLEEP-S0"),
            ("S1", "22.00.30", "SLEEP-S1"),     # dotted clock format
            ("R", "22:01:00", "SLEEP-REM"),
            ("S1", "22:01:30", "MCAP-A1"),      # CAP phase row: not an epoch
            ("R", "22:02:30", "SLEEP-REM"),     # one epoch missing before it
            ("S4", "22:03:00", "SLEEP-S4"),
            ("MT", "22:03:30", "SLEEP-MT"),
            ("S2", "22:10:00", "SLEEP-S2")]     # past the end of a 300 s recording
    p = tmp_path / "x.txt"
    write_hyp(p, rows, head)
    ep = cap.hypnogram(p, cap._clock("22:00:00"), 300.0)
    assert ep == [(0.0, 30.0, "W"), (30.0, 60.0, "N1"), (60.0, 90.0, "R"),
                  (150.0, 180.0, "R"), (180.0, 210.0, "N3"), (210.0, 240.0, "MT")]


def test_hypnogram_across_midnight(tmp_path):
    p = tmp_path / "x.txt"
    write_hyp(p, [("W", "23:59:30", "SLEEP-S0"), ("R", "00:00:00", "SLEEP-REM")])
    assert cap.hypnogram(p, cap._clock("23:59:30"), 3600.0) == [(0.0, 30.0, "W"), (30.0, 60.0, "R")]


def test_rem_runs_merge_and_minimum():
    ep = [(0, 30, "R"), (30, 60, "R"), (60, 90, "N2"), (90, 120, "R"), (150, 180, "R"), (180, 210, "R")]
    runs = cap.rem_runs(ep, 20_000)
    assert runs == [slice(0, 60 * 50), slice(150 * 50, 210 * 50)]  # 30 s runs are dropped


def test_eog_sign_matches_hmc_and_mv_scaling(tmp_path):
    fs, t = 128, np.arange(128 * 4) / 128
    s = 0.1 * np.sin(2 * np.pi * t)  # 0.1 mV = 100 uV
    p = tmp_path / "b.edf"
    write_edf(p, {"ROC-LOC": s}, fs, dims={"ROC-LOC": "mV"}, pmin=-1.0, pmax=1.0)
    with open(p, "rb") as f:
        h = f.read(256)
        dims = cap.units(h + f.read(int(h[252:256]) * 256))
    e = read_edf(open(p, "rb"), want=["ROC-LOC"])
    x, rate = cap.heog(e, "rbd1", dims)
    assert rate == fs and np.allclose(x, -1000 * s, atol=0.1)  # LOC - ROC, in uV
    p2 = tmp_path / "r.edf"
    write_edf(p2, {"LOC-A1": 100 * np.sin(2 * np.pi * t), "ROC-A2": -100 * np.sin(2 * np.pi * t)}, fs)
    e2 = read_edf(open(p2, "rb"), want=["LOC-A1", "ROC-A2"])
    x2, _ = cap.heog(e2, "n6")
    assert np.allclose(x2, 200 * np.sin(2 * np.pi * t), atol=0.1)  # left minus right


def test_load_night_end_to_end(tmp_path):
    fs, n = 128, 128 * 600
    rng = np.random.default_rng(0)
    roc_loc = 20 * rng.standard_normal(n)
    edf, txt = tmp_path / "rbd1.edf", tmp_path / "rbd1.txt"
    write_edf(edf, {"ROC-LOC": roc_loc, "C4-A1": np.zeros(n)}, fs)
    clock = [f"22:{m:02d}:{s:02d}" for m in range(10) for s in (0, 30)]
    stages = ["W"] * 4 + ["S2"] * 4 + ["R"] * 6 + ["S2"] * 2 + ["R"] * 1 + ["S2"] * 3
    ev = {"W": "SLEEP-S0", "S2": "SLEEP-S2", "R": "SLEEP-REM"}
    write_hyp(txt, [(s, c, ev[s]) for s, c in zip(stages, clock)])
    x, runs, ep = cap.load_night(edf, txt, "rbd1")
    assert len(x) == 600 * 50 and np.isfinite(x).all()
    assert runs == [slice(240 * 50, 420 * 50)]  # the lone 30 s REM epoch is dropped
    assert len(ep) == 20
    # Sign: the output follows -ROC-LOC band-passed, not +ROC-LOC.
    from scipy import signal
    sos = signal.butter(2, (0.3, 15.0), btype="band", fs=fs, output="sos")
    ref = signal.resample_poly(signal.sosfiltfilt(sos, -roc_loc), 25, 64)
    assert np.corrcoef(x, ref[:len(x)])[0, 1] > 0.95
    xc, runs_c, _ = cap.load_night(edf, txt, "rbd1", causal=True)
    assert runs_c == runs and len(xc) == len(x)


def test_clip_fraction(tmp_path):
    x = np.zeros(100 * 10)
    x[:50] = 500.0  # at the recordable maximum
    p = tmp_path / "rbd1.edf"
    write_edf(p, {"ROC-LOC": x}, 100)
    assert cap.clip_fraction(p, "rbd1") == pytest.approx(0.05)
