"""Stitched recordings go through the deployed app's own parser and rep finder; two-output forest checks."""
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.tree import DecisionTreeRegressor

from kneeml import app_recordings as ar
from kneeml import scratch

pytest.importorskip("pydantic")
APP_DIR = Path(__file__).resolve().parents[2] / "deploy" / "knee-demo"
pytestmark = pytest.mark.skipif(not (APP_DIR / "knee_demo").is_dir(), reason="deploy/knee-demo not available")


def fake_rep(rep_id, exercise, seconds, r0, height=0.4):
    t = np.arange(0, seconds + 1e-9, 0.01)
    shape = np.sin(np.pi * t / seconds) ** 2
    ohms = r0 * (1.1 + height * shape[:, None] * np.array([0.6, 1.0, 0.8]))
    return {"rep_id": rep_id, "exercise": exercise, "movement_label": "baseline", "t": t,
            "angle": 10 + 80 * shape, "ohms": ohms, "r0": r0}


def fake_session():
    r0 = np.array([30.0, 25.0, 40.0])
    reps = [fake_rep(f"R{i:03d}", e, s, r0) for i, (e, s) in
            enumerate([("sit_to_stand", 2.5), ("sit_to_stand", 2.4), ("seated_knee_extension", 1.3),
                       ("seated_knee_extension", 1.2), ("heel_slide", 1.8), ("heel_slide", 1.7)], 1)]
    return {"L": reps, "R": [dict(r, rep_id=f"R{int(r['rep_id'][1:]) + 6:03d}") for r in reps]}


def config():
    sys.path.insert(0, str(APP_DIR))
    from knee_demo.schemas import FEATURES  # noqa: F401  (import check)
    signals = sorted(f"{s}.knee.{n}" for s in "LR" for n in ["arduino_ms", "lateral", "central", "medial"])
    return {"version": "textile_activity_v1", "protocol": "static4ml_initial_rest", "evidence_ref": "test",
            "required_sides": ["L", "R"], "required_signals_by_stage": {k: signals for k in
                                                                       ["calibration", "segmentation", "features", "inference"]},
            "units": "ohm", "calibration_window_s": 1.0, "calibration_max_cv": 0.1, "min_samples": 100,
            "min_duration_s": 5.0, "min_rate_hz": 80.0, "max_rate_hz": 120.0, "max_missing_fraction": 0.05,
            "max_discarded_fraction": 0.05, "max_gap_s": 0.25, "reset_backtrack_s": 1.0, "smoothing_samples": 25,
            "prominence_percent": 5.0, "min_rep_duration_s": 0.6, "max_rep_duration_s": 10.0,
            "background_window_s": 2.0, "min_segment_samples": 20, "allow_zero_segments": True,
            "classifier_normalisation": "within_upload_repetition_zscore_v1",
            "activity_threshold_pct_per_s": 30.0, "activity_merge_gap_s": 0.8,
            "regression_feature_ranges": [[-1e9, 1e9]] * 22}


def test_stitched_recording_parses_and_every_rep_is_found(tmp_path):
    sys.path.insert(0, str(APP_DIR))
    from knee_demo import raw
    from knee_demo.settings import Settings
    streams = ar.stitch_session(fake_session(), seed=1)
    assert len(streams["L"]["time"]) == len(streams["R"]["time"])
    assert streams["L"]["label"][:100] == ["rest"] * 100           # 1 s calibration rest at R0 comes first
    path = ar.write_static4ml(tmp_path / "session.csv", streams)
    settings = Settings(data_dir=tmp_path / "d", release_dir=tmp_path / "r", signing_secret="c" * 40)
    batch = raw.extract_features(raw.validate_and_segment(path, config(), settings), config())
    labels = ar.label_segments(batch.items, streams)
    reps = [(i["side"], l["label"]) for i, l in zip(batch.items, labels)
            if i["segment_kind"] == "repetition_candidate" and l["label"] not in (None, "none_detected")]
    for side in "LR":
        assert sorted(lab for s, lab in reps if s == side) == sorted(
            ["sit_to_stand"] * 2 + ["seated_knee_extension"] * 2 + ["heel_slide"] * 2)
    walking = [l for l in labels if l["negative_kind"] == "walking"]
    assert walking and all(l["label"] == "none_detected" for l in walking)
    # The app's R0 is the calibration rest, so a rep's top reaches about (1.1 + 0.4) - 1 = 50% for central.
    central_p90 = batch.values[[i for i, l in enumerate(labels) if l["label"] == "sit_to_stand"], 8]
    assert np.all((central_p90 > 35) & (central_p90 < 55))


def test_label_segments_shares_and_targets():
    streams = {"L": {"label": ["rest"] * 50 + ["heel_slide"] * 150, "rep_id": [""] * 50 + ["R001"] * 150,
                     "angle": np.r_[np.full(50, 20.0), np.linspace(20, 120, 150)]}}
    items = [{"side": "L", "start_s": 0.0, "end_s": 1.99}, {"side": "L", "start_s": 0.0, "end_s": 0.4}]
    full, rest = ar.label_segments(items, streams)
    assert full["label"] == "heel_slide" and full["share"] == pytest.approx(0.75)
    assert full["min_angle"] == 20 and full["rom"] == pytest.approx(100)
    assert rest["label"] == "none_detected" and rest["negative_kind"] == "rest"
    half = ar.label_segments([{"side": "L", "start_s": 0.0, "end_s": 0.99}], streams)[0]
    assert half["label"] is None                                    # 50/50: ambiguous, left out of training


def test_two_output_tree_matches_sklearn_and_one_output_is_unchanged():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(300, 4))
    Y = np.c_[2 * X[:, 0] + rng.normal(size=300), np.where(X[:, 1] > 0, 5.0, -5.0)]
    ours = scratch.DecisionTree("regression", max_depth=4).fit(X, Y)
    ref = DecisionTreeRegressor(max_depth=4, random_state=0).fit(X, Y)
    np.testing.assert_allclose(ours.predict(X), ref.predict(X), atol=1e-9)
    single = scratch.DecisionTree("regression", max_depth=4).fit(X, Y[:, 0])
    np.testing.assert_allclose(single.predict(X), DecisionTreeRegressor(max_depth=4).fit(X, Y[:, 0]).predict(X),
                               atol=1e-9)
    assert single.predict(X).ndim == 1 and ours.predict(X).shape == (300, 2)
