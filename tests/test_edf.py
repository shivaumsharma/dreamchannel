import io

import numpy as np

from dreamchannel.data.edf import read_edf
from dreamchannel.data.twc import status_onsets


def make_edf(channels: dict[str, np.ndarray], fs: int, pmin=-500.0, pmax=500.0):
    """Write a tiny valid EDF into memory, one-second records."""
    labels = list(channels)
    ns, n_rec = len(labels), len(next(iter(channels.values()))) // fs

    def pad(s, w):
        return str(s).ljust(w)[:w].encode("latin1")

    h = (pad(0, 8) + pad("", 80) + pad("", 80) + pad("01.01.00", 8)
         + pad("00.00.00", 8) + pad(256 * (ns + 1), 8) + pad("", 44)
         + pad(n_rec, 8) + pad(1, 8) + pad(ns, 4))
    fields = [(labels, 16), (["" ] * ns, 80), (["uV"] * ns, 8),
              ([pmin] * ns, 8), ([pmax] * ns, 8), ([-32768] * ns, 8),
              ([32767] * ns, 8), ([""] * ns, 80), ([fs] * ns, 8), ([""] * ns, 32)]
    for vals, w in fields:
        h += b"".join(pad(v, w) for v in vals)
    gain = (pmax - pmin) / 65535
    digital = {k: np.round((v - pmin) / gain - 32768).astype("<i2")
               for k, v in channels.items()}
    body = b"".join(digital[k][r * fs:(r + 1) * fs].tobytes()
                    for r in range(n_rec) for k in labels)
    return io.BytesIO(h + body)


def test_roundtrip_physical_values():
    fs = 100
    t = np.arange(3 * fs) / fs
    x = 200 * np.sin(2 * np.pi * 1.0 * t)
    e = read_edf(make_edf({"R-HEOG": x, "EMG": -x}, fs))
    assert e.labels == ["R-HEOG", "EMG"] and e.n_records == 3
    assert np.max(np.abs(e.channel("R-HEOG") - x)) < 0.02  # quantisation only
    assert np.max(np.abs(e.channel("EMG") + x)) < 0.02


def test_want_limits_decoding():
    fs = 10
    e = read_edf(make_edf({"A": np.zeros(20), "B": np.ones(20)}, fs), want=["B"])
    assert list(e.signals) == ["B"]


def test_segments_merge_bursts_and_add_lead():
    from dreamchannel.data.twc import segments
    # three prompts 20 s apart form one segment; a lone prompt much later another
    segs = segments([100.0, 120.0, 140.0, 400.0], dur=1000.0)
    assert segs == [(40.0, 180.0), (340.0, 440.0)]
    # end of recording cuts the tail
    assert segments([990.0], dur=1000.0) == [(930.0, 1000.0)]


def test_tile_pages_do_not_overlap_and_cover_segment():
    from dreamchannel.data.twc import tile
    pages = tile(40.0, 180.0)
    assert pages == [(40.0, 50.0), (90.0, 50.0), (140.0, 40.0)]
    assert tile(0.0, 3.0) == []  # under MIN_CORE_S


def test_render_hides_post_context_for_short_core():
    from dreamchannel.data.twc import CTX_S, OUT_FS, PAGE_S, render
    tr = {"heog": np.arange(1000 * OUT_FS, dtype=float)}
    full = render(tr, 100.0, PAGE_S, dur=1000.0)["heog"]
    short = render(tr, 100.0, 20.0, dur=1000.0)["heog"]
    n = int((PAGE_S + 2 * CTX_S) * OUT_FS)
    assert len(full) == len(short) == n
    assert not np.isnan(full).any()
    k = int((CTX_S + 20.0) * OUT_FS)  # end of the short core
    assert not np.isnan(short[:k]).any() and np.isnan(short[k:]).all()


def test_clip_mask_flags_rail_samples():
    from dreamchannel.data.twc import clip_mask
    x = np.zeros(1000)
    x[500] = 220.0
    m = clip_mask(x, -220.0, 220.0, fs=1000)
    assert m.sum() == 1 and m[25]


def test_status_onsets_finds_code_steps():
    s = np.zeros(100)
    s[10:15] = 7
    s[40:41] = 29
    s[41:50] = 29  # held code counts once
    assert status_onsets(s, 100) == [(10, 7), (40, 29)]


def test_sleepedf_hypnogram_tal_parsing(tmp_path):
    from dreamchannel.data.sleepedf import hypnogram
    hdr = bytearray(b" " * 512)
    hdr[252:256] = b"1   "
    tal = (b"+0\x14\x14\x00" + b"+0\x1530\x14Sleep stage W\x14\x00"
           + b"+30\x1560\x14Sleep stage R\x14\x00" + b"+90\x1530\x14Sleep stage 4\x14\x00"
           + b"+120\x1530\x14Sleep stage ?\x14\x00")
    p = tmp_path / "h.edf"
    p.write_bytes(bytes(hdr) + tal)
    assert hypnogram(p) == [(0.0, 30.0, "W"), (30.0, 90.0, "R"), (90.0, 120.0, "N3")]
