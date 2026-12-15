from dreamchannel.channel import ChannelParams
from dreamchannel.session import SessionParams, evaluate_sessions

PERFECT = ChannelParams(p_correct=1.0, p_wrong=0.0, p_ambiguous=0.0,
                        p_none=0.0, p_false_signal_dream=0.0)


def test_perfect_detector_and_dreamer_never_wrong():
    sp = SessionParams(fa_per_h=0.0, sens=1.0, dream_made=False)
    r = evaluate_sessions("fixed_count", 4, sp, PERFECT, n_lucid=500)
    assert r["correct"] == 1.0 and r["total_wrong"] == 0.0 and r["false_sessions"] == 0.0


def test_false_starts_scale_with_fa_rate():
    lo = evaluate_sessions("fixed_count", 4, SessionParams(fa_per_h=1.0), n_lucid=3000)
    hi = evaluate_sessions("fixed_count", 4, SessionParams(fa_per_h=30.0), n_lucid=3000)
    assert hi["false_sessions"] > 10 * lo["false_sessions"]
    assert abs(lo["false_sessions"] - 1.0) < 0.15  # 1/h x 60 min, no handshake


def test_handshake_blocks_most_false_sessions():
    base = SessionParams(fa_per_h=35.0)
    hs = SessionParams(fa_per_h=35.0, handshake_m=3, handshake_retries=2)
    a = evaluate_sessions("fixed_count", 4, base, n_lucid=3000)
    b = evaluate_sessions("fixed_count", 4, hs, n_lucid=3000)
    # At 35/h a 30 s window holds a false alarm ~25% of the time; with a 1-in-3
    # echo and 2 tries, ~16% of false sessions still get through.
    assert b["false_sessions"] < 0.25 * a["false_sessions"]
    assert b["true_opened"] < a["true_opened"]  # the price: real sessions lost too


def test_missed_detections_reduce_opened_sessions():
    r = evaluate_sessions("fixed_count", 4, SessionParams(fa_per_h=0.0, sens=0.5),
                          n_lucid=4000)
    assert abs(r["true_opened"] - 0.5) < 0.03


def test_early_stop_trades_real_answers_for_fewer_false_ones():
    # Real dreamers are silent on 61% of prompts, so silence is a weak cue:
    # early stop removes some false-session errors and some real answers.
    a = evaluate_sessions("fixed_count", 4, SessionParams(fa_per_h=35.0), n_lucid=2000)
    b = evaluate_sessions("fixed_count", 4, SessionParams(fa_per_h=35.0, stop_after_silence=2),
                          n_lucid=2000)
    assert b["false_wrong"] < a["false_wrong"]
    assert b["correct"] < a["correct"]
