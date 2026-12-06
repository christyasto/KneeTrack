"""The live-window classifier: causal features, exported forest, and live == batch."""
import numpy as np
import pytest

from kneeml import live_window as lw
from kneeml import scratch


def fake_leg(seconds=45.0, seed=0):
    """Still for 2 s, then bursts of movement and rest: enough to exercise every feature and the buffer trim."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * lw.HZ)) / lw.HZ
    r0 = np.array([600.0, 500.0, 700.0])
    wave = np.where(t > 2, np.sin(2 * np.pi * 0.4 * t) ** 2 * (np.sin(2 * np.pi * 0.05 * t) > 0), 0.0)
    ohms = r0 * (1 + 0.3 * wave[:, None] * np.array([1.0, -0.5, 0.8]) + rng.normal(0, 0.002, (len(t), 3)))
    labels = np.where(wave > 0.05, "heel_slide", "rest")
    return t, ohms, labels


def tiny_model(window_s=2.0, frames=3, feature_set="all"):
    t, ohms, labels = fake_leg()
    prep = lw.prepare(ohms, t)
    ends = np.arange(int(window_s * lw.HZ) - 1, len(t), 10)
    X = lw.window_features(prep, ends, window_s)[:, lw.FEATURE_SETS[feature_set]]
    y = lw.window_labels(labels, ends)
    forest = scratch.RandomForest(n_estimators=5, max_depth=6, min_samples_leaf=5, random_state=0).fit(X, y)
    meta = {"window_s": window_s, "hop_s": 0.1, "smoothing_frames": frames, "feature_set": feature_set}
    return forest, lw.ForestArrays.from_forest(forest, meta)


def test_features_are_causal():
    t, ohms, _ = fake_leg()
    ends = np.array([500, 1500, 2500])
    before = lw.window_features(lw.prepare(ohms, t), ends, 2.0)
    changed = ohms.copy()
    changed[2501:] *= 1.7                                # change only the future of the last window
    after = lw.window_features(lw.prepare(changed, t), ends, 2.0)
    np.testing.assert_allclose(before, after, rtol=1e-9, atol=1e-9)
    assert before.shape == (3, len(lw.FEATURE_NAMES))


def test_window_labels_group_non_exercise_as_none():
    labels = ["rest", "heel_slide", "transition", "walking", "sit_to_stand"]
    assert lw.window_labels(labels, [0, 1, 2, 3, 4]).tolist() == [
        "none_detected", "heel_slide", "none_detected", "none_detected", "sit_to_stand"]


def test_calibration_needs_a_still_second():
    t, ohms, _ = fake_leg()
    moving = ohms.copy()
    moving[:100] *= np.linspace(0.5, 1.5, 100)[:, None]
    with pytest.raises(ValueError):
        lw.calibrate(moving, t)


def test_exported_forest_matches_the_trained_forest(tmp_path):
    forest, arrays = tiny_model()
    path = tmp_path / "m.npz"
    arrays.save(path)
    loaded = lw.ForestArrays.load(path)
    X = np.random.default_rng(1).normal(0, 20, (300, len(lw.FEATURE_NAMES)))
    np.testing.assert_allclose(loaded.predict_proba(X), forest.predict_proba(X), atol=1e-6)
    assert loaded.meta["window_s"] == 2.0 and loaded.classes == [str(c) for c in forest.classes_]


@pytest.mark.parametrize("window_s,feature_set", [(2.0, "all"), (3.0, "shape_only")])
def test_live_stream_gives_the_batch_guesses(window_s, feature_set):
    """Bluetooth-sized packets of 8 samples, 45 s long so the live buffer is trimmed many times."""
    _, arrays = tiny_model(window_s, frames=3, feature_set=feature_set)
    t, ohms, _ = fake_leg(seed=5)
    live = lw.LiveClassifier(arrays)
    guesses = []
    for k in range(0, len(t), 8):
        guesses += live.push(t[k:k + 8], ohms[k:k + 8])
    first = int(window_s * lw.HZ) - 1
    ends = np.arange(first, len(t), 10)
    p = lw.smooth_probabilities(arrays.predict_proba(
        lw.window_features(lw.prepare(ohms, t), ends, window_s)[:, lw.FEATURE_SETS[feature_set]]), 3)
    assert len(guesses) == len(ends)
    live_p = np.array([[g["probabilities"][c] for c in arrays.classes] for g in guesses])
    np.testing.assert_allclose(live_p, p, atol=1e-9)
    assert [g["time"] for g in guesses] == pytest.approx(t[ends].tolist())
