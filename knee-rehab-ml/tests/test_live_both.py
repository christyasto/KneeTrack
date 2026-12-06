"""The two-knee live model: joint recordings, knee-order-free features, and live == batch."""
import numpy as np
import pytest

from kneeml import app_recordings as ar
from kneeml import live_both as lb
from kneeml import live_window as lw
from kneeml import scratch


def fake_rep(exercise, rep_id, seconds, r0, amp):
    t = np.arange(int(seconds * 100)) / 100
    bend = np.sin(np.pi * t / t[-1]) ** 2
    return {"exercise": exercise, "rep_id": rep_id, "r0": r0, "t": t, "angle": 90 * bend,
            "ohms": r0 * (1 + amp * bend[:, None] * np.array([1.0, -0.5, 0.8]))}


def fake_session():
    reps = {}
    for side, r0 in [("L", np.array([600.0, 500.0, 700.0])), ("R", np.array([550.0, 450.0, 650.0]))]:
        reps[side] = ([fake_rep("sit_to_stand", f"S{k}", 2.5, r0, 0.4) for k in range(2)]
                      + [fake_rep("heel_slide", f"H{k}", 1.6, r0, 0.3) for k in range(2)])
    return reps


def test_joint_recording_moves_one_knee_or_both():
    s = ar.stitch_together(fake_session(), seed=0)
    label, rep_id = np.array(s["label"]), np.array(s["rep_id"])
    assert len(label) == len(s["L"]["ohms"]) == len(s["R"]["ohms"]) == len(s["time"])
    assert label[0] == "rest"                                    # the calibration second is still
    for rep in set(rep_id[label == "heel_slide"]):               # one knee moves, the other far less
        on = rep_id == rep
        moved = {side: np.ptp(s[side]["ohms"][on][:, 0]) / s[side]["ohms"][on][0, 0] for side in "LR"}
        assert max(moved.values()) > 0.2 and min(moved.values()) < 0.5 * max(moved.values())   # the other knee follows a little
    for rep in set(rep_id[label == "sit_to_stand"]):             # both knees move together
        on = rep_id == rep
        assert rep.count("+") == 1
        assert all(np.ptp(s[side]["ohms"][on][:, 0]) / s[side]["ohms"][on][0, 0] > 0.2 for side in "LR")


def test_pair_features_do_not_care_which_leg_is_which():
    rng = np.random.default_rng(0)
    left, right = rng.normal(0, 5, (50, len(lw.FEATURE_NAMES))), rng.normal(0, 5, (50, len(lw.FEATURE_NAMES)))
    np.testing.assert_allclose(lb.pair_features(left, right), lb.pair_features(right, left))
    assert lb.pair_features(left, right).shape == (50, len(lb.PAIR_NAMES))


def tiny_model(window_s, frames):
    s = ar.stitch_together(fake_session(), seed=1)
    ends = np.arange(299, len(s["time"]), 10)                    # as the training script: from the 3 s mark
    X = lb.pair_features(*(lw.window_features(lw.prepare(s[side]["ohms"], s["time"]), ends, window_s) for side in "LR"))
    forest = scratch.RandomForest(n_estimators=5, max_depth=6, min_samples_leaf=5, random_state=0).fit(
        X, lw.window_labels(s["label"], ends))
    return lw.ForestArrays.from_forest(forest, {"window_s": window_s, "hop_s": 0.1, "smoothing_frames": frames})


@pytest.mark.parametrize("window_s", [1.0, 2.0])
def test_live_stream_from_two_boards_gives_the_batch_guesses(window_s):
    model = tiny_model(window_s, frames=3)
    s = ar.stitch_together(fake_session(), seed=2)
    live, guesses = lb.LiveBoth(model), []
    for k in range(0, len(s["time"]), 8):                        # the boards' packets arrive in turn
        guesses += live.push("right", s["time"][k:k + 8], s["R"]["ohms"][k:k + 8])
        guesses += live.push("left", s["time"][k:k + 8], s["L"]["ohms"][k:k + 8])
    n = int(window_s * lw.HZ)
    first = max(n - 1, 100)
    first += (-(first - (n - 1))) % 10
    ends = np.arange(first, len(s["time"]), 10)
    X = lb.pair_features(*(lw.window_features(lw.prepare(s[side]["ohms"], s["time"]), ends, window_s) for side in "LR"))
    p = lw.smooth_probabilities(model.predict_proba(X), 3)
    assert len(guesses) == len(ends)
    np.testing.assert_allclose([[g["probabilities"][c] for c in model.classes] for g in guesses], p, atol=1e-9)


def test_a_knee_that_moves_during_calibration_is_refused():
    s = ar.stitch_together(fake_session(), seed=3)
    live = lb.LiveBoth(tiny_model(2.0, 1))
    moving = s["R"]["ohms"][:120] * np.linspace(0.5, 1.5, 120)[:, None]
    live.push("left", s["time"][:120], s["L"]["ohms"][:120])
    with pytest.raises(ValueError):
        live.push("right", s["time"][:120], moving)


def test_memory_holds_the_exercise_through_a_pause_then_lets_go():
    classes = lw.CLASSES                                          # heel, extension, sit-to-stand, none
    heel, ext, none = [0.9, 0.05, 0, 0.05], [0.05, 0.9, 0, 0.05], [0.1, 0.05, 0, 0.85]
    P = [heel] * 10 + [none] * 50 + [ext] * 3                     # 1 s rep, 5 s pause, then a new exercise
    shown, held = lb.apply_memory(np.array(P), classes, hold_factor=2.0, boost=0.0)
    assert list(shown[:10]) == ["heel_slide"] * 10
    assert list(shown[10:30]) == ["heel_slide"] * 20 and held[10:30].all()       # held for 2 x 1 s
    assert list(shown[30:60]) == ["none_detected"] * 30 and not held[30:60].any()
    assert list(shown[60:]) == ["seated_knee_extension"] * 3                       # a new exercise shows at once
    unchanged, _ = lb.apply_memory(np.array(P), classes, hold_factor=0.0, boost=0.0)
    assert list(unchanged) == [classes[int(np.argmax(p))] for p in P]


def test_memory_leans_towards_the_remembered_exercise():
    close = [0.40, 0.45, 0, 0.15]                                 # extension just ahead of heel slide
    P = np.array([[0.9, 0.05, 0, 0.05]] * 5 + [close] * 3)
    assert lb.apply_memory(P, lw.CLASSES, 2.0, boost=1.0)[0][-1] == "heel_slide"
    assert lb.apply_memory(P, lw.CLASSES, 2.0, boost=0.0)[0][-1] == "seated_knee_extension"
