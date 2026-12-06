"""textile_activity_v1 rep finder and the within-upload classifier normalisation (hand-checkable signals)."""
import numpy as np
import pytest
from pydantic import ValidationError

from knee_demo.forest import normalise_within_upload, predict_batch
from knee_demo.raw import FeatureBatch, activity_intervals
from knee_demo.schemas import Preprocessing
from tests.fixtures import profile


def activity_profile(**changes):
    config = {**profile(), "version": "textile_activity_v1", "activity_threshold_pct_per_s": 15.0,
              "activity_merge_gap_s": 0.5, "smoothing_samples": 5, "min_rep_duration_s": 0.5,
              "max_rep_duration_s": 5.0}
    config.update(changes)
    return config


def bump(t, start, length, height=30.0):
    """A smooth rise and fall of `height` percent between start and start + length."""
    u = np.clip((t - start) / length, 0, 1)
    return height * np.sin(np.pi * u) ** 2


def test_profile_versions_and_their_settings():
    Preprocessing.model_validate(activity_profile())
    Preprocessing.model_validate(profile())                       # original adapter still valid as before
    with pytest.raises(ValidationError):
        Preprocessing.model_validate(activity_profile(activity_merge_gap_s=None))
    with pytest.raises(ValidationError):
        Preprocessing.model_validate({**profile(), "activity_threshold_pct_per_s": 15.0, "activity_merge_gap_s": 0.5})
    with pytest.raises(ValidationError):
        Preprocessing.model_validate({**profile(), "classifier_normalisation": "per_feature_magic"})


def test_activity_finds_each_burst_between_still_periods():
    config = Preprocessing.model_validate(activity_profile())
    t = np.arange(0, 12, 0.01)
    z = np.zeros((len(t), 3))
    z[:, 1] = bump(t, 2.0, 1.5) + bump(t, 6.0, 2.0)
    z[:, 0] = 0.5 * z[:, 1]
    found = activity_intervals(t, z, config)
    assert len(found) == 2
    for (left, right, kind), (start, length) in zip(found, [(2.0, 1.5), (6.0, 2.0)]):
        assert kind == "repetition_candidate"
        assert abs(t[left] - start) < 0.2 and abs(t[right] - (start + length)) < 0.2


def test_short_pause_inside_a_rep_is_merged_and_long_pause_is_not():
    t = np.arange(0, 12, 0.01)
    z = np.zeros((len(t), 3))
    z[:, 2] = bump(t, 2.0, 1.0) + bump(t, 3.3, 1.0)              # 0.3 s apart: one rep with a pause at the turn
    z[:, 2] += bump(t, 7.0, 1.0)                                   # 2.7 s later: a separate rep
    found = activity_intervals(t, z, Preprocessing.model_validate(activity_profile()))
    assert [round(t[r] - t[l], 1) for l, r, _ in found] == pytest.approx([2.3, 1.0], abs=0.2)


def test_too_long_or_too_short_bursts_are_not_candidates():
    t = np.arange(0, 20, 0.01)
    z = np.zeros((len(t), 3))
    z[:, 1] = bump(t, 1.0, 9.0, height=300) + bump(t, 14.0, 0.2, height=10)
    assert activity_intervals(t, z, Preprocessing.model_validate(activity_profile())) == []


def test_normalise_within_upload_uses_repetition_candidates_only():
    values = np.array([[1.0, 5.0], [3.0, 5.0], [100.0, 7.0]])
    kinds = ["repetition_candidate", "repetition_candidate", "background_window"]
    scaled = normalise_within_upload(values, kinds)
    np.testing.assert_allclose(scaled[:2, 0], [-1, 1])            # mean 2, sd 1 from the two candidates
    np.testing.assert_allclose(scaled[2], [98.0, 2.0])             # background uses the same statistics
    np.testing.assert_allclose(scaled[:2, 1], [0, 0])               # constant over candidates: scale 1
    np.testing.assert_allclose(normalise_within_upload(values[2:], kinds[2:]), [[0.0, 0.0]])


def item(ordinal, kind="repetition_candidate"):
    return {"segment_id": f"S{ordinal:05d}", "ordinal": ordinal, "side": "L", "segment_kind": kind,
            "start_s": float(ordinal), "end_s": ordinal + 0.9, "duration_s": 0.9}


def test_classifier_sees_normalised_features_and_regressor_raw_ones():
    split = {"children_left": [1, -1, -1], "children_right": [2, -1, -1], "feature_index": [0, -1, -1],
             "threshold": [0.0, None, None],
             "leaf_value": [None, [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]}
    regressor = {"algorithm": "random_forest_min_rom_regressor_v1", "n_features": 22, "target": "peak_flexion_deg",
                 "outputs": ["min_angle_deg", "raw_rom_deg"],
                 "postprocessing": "mean_minimum_plus_nonnegative_mean_rom_v1", "units": "degrees",
                 "training_population": "healthy", "target_provenance": "simulated",
                 "trees": [{"children_left": [1, -1, -1], "children_right": [2, -1, -1], "feature_index": [0, -1, -1],
                            "threshold": [2.0, None, None], "leaf_value": [None, [10.0, 40.0], [20.0, 60.0]]}]}
    params = {"classifier": {"algorithm": "random_forest_classifier_v1", "n_features": 22,
                             "classes": ["heel_slide", "seated_knee_extension", "sit_to_stand", "none_detected"],
                             "trees": [split]},
              "regressor": regressor,
              "decision_policy": {"version": "mean_leaf_probability_v1", "thresholds": [.5] * 4,
                                  "min_probability_gap": .1, "tie_policy": "abstain", "probabilities_calibrated": False,
                                  "evidence_ref": "synthetic_test"}}
    values = np.ones((2, 22))
    values[:, 0] = [1.0, 3.0]                                     # raw: both > 0; normalised: -1 and +1
    batch = FeatureBatch([item(1), item(2)], values, [], 0, 0)
    plain = predict_batch(batch, {**params, "preprocessing": profile()})
    assert [row["exercise"]["label"] for row in plain] == ["seated_knee_extension"] * 2
    scaled_config = {**profile(), "classifier_normalisation": "within_upload_repetition_zscore_v1"}
    scaled = predict_batch(batch, {**params, "preprocessing": scaled_config})
    assert [row["exercise"]["label"] for row in scaled] == ["heel_slide", "seated_knee_extension"]
    # The regressor split (threshold 2 on the raw value) still sees 1.0 and 3.0.
    assert [row["flexion"]["value_deg"] for row in scaled] == [50.0, 80.0]


def test_single_candidate_upload_stays_finite():
    values = np.full((1, 22), 4.0)
    np.testing.assert_allclose(normalise_within_upload(values, ["repetition_candidate"]), np.zeros((1, 22)))
