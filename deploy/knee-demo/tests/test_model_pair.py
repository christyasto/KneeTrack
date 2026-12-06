"""Release-pair integrity and independently hand-checkable output conversion."""
import copy
import json
import pickle

import numpy as np
import pytest

from knee_demo.bundle import MODEL_FILES, artifact_hashes, export_models, load_models, validate_bundle
from knee_demo.common import AppError, sha256_file, write_json
from knee_demo.forest import forest_mean, peak_from_minimum_rom
from tests.fixtures import leaf_tree


def test_two_fixed_named_artifacts_round_trip(settings, release):
    paths = export_models(release, settings.release_dir)
    assert {path.rsplit("\\", 1)[-1].rsplit("/", 1)[-1] for path in paths.values()} == set(MODEL_FILES.values())
    assert not (settings.release_dir / "model.pkl").exists()
    loaded = load_models(settings.release_dir, artifact_hashes(settings.release_dir))
    assert loaded == release


def test_export_bytes_do_not_depend_on_dictionary_insertion_order(settings, release, tmp_path):
    def reversed_keys(value):
        if isinstance(value, dict): return {key: reversed_keys(value[key]) for key in reversed(value)}
        if isinstance(value, list): return [reversed_keys(item) for item in value]
        return value
    other = tmp_path / "reordered_export"
    export_models(reversed_keys(release), other)
    assert artifact_hashes(other) == artifact_hashes(settings.release_dir)


@pytest.mark.parametrize("defect", ["missing", "modified", "kind", "pair_id", "preprocessing", "provenance", "parity"])
def test_mixed_partial_or_modified_pair_rejects(settings, release, defect):
    root = settings.release_dir
    expected_hashes = artifact_hashes(root)
    path = root / MODEL_FILES["regressor"]
    if defect == "missing":
        path.unlink()
    elif defect == "modified":
        path.write_bytes(path.read_bytes() + b"trailing")
    else:
        # The test harness edits only its own trusted plain-data fixture.
        artifact = pickle.loads(path.read_bytes())
        if defect == "kind": artifact["artifact_kind"] = "classifier"
        if defect == "pair_id": artifact["bundle_id"] = "different_training_run"
        if defect == "preprocessing": artifact["preprocessing"]["prominence_percent"] = 11.0
        if defect == "provenance": artifact["provenance"]["source_commit"] = "different_commit"
        if defect == "parity": artifact["parity"]["fixtures"][0]["id"] = "other_fixture"
        path.write_bytes(pickle.dumps(artifact, protocol=4))
        expected_hashes[MODEL_FILES["regressor"]] = sha256_file(path)
    with pytest.raises(ValueError):
        load_models(root, expected_hashes)


@pytest.mark.parametrize("approved", [{}, {"model.pkl": "a" * 64},
                                      {filename: "not_a_hash" for filename in MODEL_FILES.values()}])
def test_both_fixed_name_hashes_required(settings, release, approved):
    with pytest.raises(ValueError): load_models(settings.release_dir, approved)


def test_conversion_averages_before_clipping_and_addition(release):
    head = copy.deepcopy(release["regressor"])
    head["trees"] = [leaf_tree([10.0, -20.0]), leaf_tree([20.0, 10.0])]
    raw = forest_mean(np.zeros((1, 22)), head, False)
    np.testing.assert_array_equal(raw, [[15.0, -5.0]])
    # mean minimum=15, mean ROM=-5: 15+max(0,-5)=15.
    # Clipping each tree first would incorrectly yield (10+30)/2=20.
    np.testing.assert_array_equal(peak_from_minimum_rom(raw), [15.0])


def test_conversion_positive_zero_and_negative_rom():
    np.testing.assert_array_equal(peak_from_minimum_rom([[15, 70], [15, 0], [15, -5], [-10, 20]]),
                                  [85, 15, 15, 10])


@pytest.mark.parametrize("raw", [[15, 70], [[15]], [[15, 70, 1]], [[float("nan"), 2]],
                                 [[15, float("inf")]], [[1.7e308, 1.7e308]]])
def test_bad_or_overflowing_conversion_is_failure(raw):
    with pytest.raises(AppError, match="MODEL_RUNTIME_ERROR"):
        peak_from_minimum_rom(raw)


@pytest.mark.parametrize("defect", ["scalar_leaf", "reordered_outputs", "postprocessing", "training_library"])
def test_regression_and_manual_training_contract(release, defect):
    pair = copy.deepcopy(release)
    if defect == "scalar_leaf": pair["regressor"]["trees"][0] = leaf_tree(80.0)
    if defect == "reordered_outputs": pair["regressor"]["outputs"].reverse()
    if defect == "postprocessing": pair["regressor"]["postprocessing"] = "clip_each_tree"
    if defect == "training_library": pair["provenance"]["training_implementation"] = "sklearn"
    with pytest.raises(ValueError): validate_bundle(pair)


def test_missing_training_evidence_rejects(settings, release):
    from knee_demo.bundle import admit_release
    root = settings.release_dir
    approval = json.loads((root / "approval.json").read_text())
    approval["evidence_files"] = {}
    write_json(root / "approval.json", approval)
    with pytest.raises(ValueError, match="evidence references"):
        admit_release(root, settings)


def test_full_parity_report_binds_both_current_model_hashes(settings, release):
    from knee_demo.bundle import admit_release
    root = settings.release_dir
    changed = copy.deepcopy(release)
    changed["regressor"]["trees"][0]["leaf_value"][0][1] += 1.0
    export_models(changed, root)
    approval = json.loads((root / "approval.json").read_text())
    approval["model_hashes"] = artifact_hashes(root)
    write_json(root / "approval.json", approval)
    with pytest.raises(ValueError, match="Full release parity"):
        admit_release(root, settings, smoke=False)


def test_release_verification_records_both_hashes(settings, release):
    from knee_demo.release import verify
    hashes = artifact_hashes(settings.release_dir)
    result = verify(settings, hashes)
    assert result["passed"] is True
    assert json.loads((settings.release_dir / "full-parity.json").read_text())["model_hashes"] == hashes
