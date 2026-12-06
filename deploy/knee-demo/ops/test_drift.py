"""Tests for ops/drift_check.py, ops/drift_demo.py and ops/make_drift_csv.py (run: python -m pytest ops -q)."""
import csv
import io
import json
import math
import secrets
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import drift_check  # noqa: E402
import drift_demo  # noqa: E402
import make_drift_csv  # noqa: E402
from knee_demo.raw import RAW_HEADER  # noqa: E402
from knee_demo.settings import Settings  # noqa: E402
from tests.fixtures import build_test_release  # noqa: E402


def session_csv(seed, rows=240, rate_hz=4):
    """Synthetic SIMULATED recording: 1 s rest, then repeated knee bends of random size, plus noise."""
    rng = np.random.default_rng(seed)
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\r\n")
    for row in [["Device Information", "SYNTHETIC TEST ONLY"], ["LEFT Knee Device", "TEST L", "LEFT Thigh Device", "TEST LT"],
                ["LEFT Device Address", "synthetic"], ["RIGHT Knee Device", "TEST R", "RIGHT Thigh Device", "TEST RT"],
                ["RIGHT Device Address", "synthetic"], [], RAW_HEADER]:
        writer.writerow(row)
    period, bends = 4.0, rng.uniform(15, 35, size=rows)
    for index in range(rows):
        t = index / rate_hz
        phase = (t - 1.5) % period
        bend = bends[int((t - 1.5) // period)] if t >= 1.5 else 0.0
        excursion = max(0.0, bend * (1 - abs(phase - 1.0))) if t >= 1.5 else 0.0
        stamp = "2026-11-15T00:00:00+00:00"
        sides = []
        for offset in (0, 10000):
            values = [100 * ratio + excursion * ratio + rng.normal(0, 0.2) for ratio in (0.8, 1.0, 1.2)]
            sides.append([str(index * 250 + offset), *map(str, values), "1", "0", "0", "0"])
        knee = ["LEFT", stamp, *sides[0]]
        right = ["RIGHT", stamp, *sides[1]]
        thigh = ["LEFT THIGH", stamp, str(index * 250 + 20000), "1", "0", "0", "0", "0", "0", "9.8"]
        right_thigh = ["RIGHT THIGH", stamp, str(index * 250 + 30000), "1", "0", "0", "0", "0", "0", "9.8"]
        writer.writerow(knee + right + [str(t), str(t)] + thigh + right_thigh + [str(t), str(t)])
    return output.getvalue().encode("utf-8")


@pytest.fixture(scope="module")
def release(tmp_path_factory):
    root = tmp_path_factory.mktemp("drift")
    settings = Settings(data_dir=root / "data", release_dir=root / "release",
                        signing_secret=secrets.token_urlsafe(32), allow_test_release=True)
    build_test_release(settings.release_dir, settings)
    return settings.release_dir


def write_set(folder, seeds, scenario=None, strength=None):
    folder.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        data = session_csv(seed)
        if scenario:
            data = make_drift_csv.transform(data, scenario, strength, seed)
        (folder / f"s{seed}.csv").write_bytes(data)
    return folder


# ------------------------------------------------------------------ statistics

def test_ks_matches_known_behaviour():
    rng = np.random.default_rng(1)
    a = rng.normal(0, 1, 400)
    assert drift_check.ks_2samp(a, a) == (0.0, 1.0)
    d, p = drift_check.ks_2samp(a, rng.normal(0, 1, 400))
    assert p > 0.01
    d, p = drift_check.ks_2samp(a, rng.normal(0.5, 1, 400))
    assert d > 0.15 and p < 1e-6
    # Textbook: D = 0.5 with n = m = 20 gives p of about 0.012.
    d, p = drift_check.ks_2samp(np.arange(20), np.arange(10, 30))
    assert d == 0.5 and 0.008 < p < 0.016


@pytest.mark.parametrize("dof,statistic,expected", [(1, 3.841459, 0.05), (3, 7.814728, 0.05), (2, 9.210340, 0.01), (10, 2.0, 0.996340)])
def test_chi_square_p_values_match_tables(dof, statistic, expected):
    assert math.isclose(drift_check.gamma_q(dof / 2, statistic / 2), expected, abs_tol=2e-6)


def test_chi_square_homogeneity():
    same = drift_check.chi_square_homogeneity([50, 30, 20, 0], [50, 30, 20, 0])
    assert same["statistic"] == 0 and same["dof"] == 2 and math.isclose(same["p_value"], 1.0)
    changed = drift_check.chi_square_homogeneity([80, 10, 10, 0], [20, 40, 40, 0])
    assert changed["p_value"] < 1e-10


def test_psi_matches_hand_calculation():
    reference = np.arange(1000.0)
    assert drift_check.psi(reference, reference) == 0.0
    # All current values in the top reference decile: 9 bins at the 1e-4 floor, one bin at 1.0.
    expected = 9 * (1e-4 - 0.1) * math.log(1e-4 / 0.1) + 0.9 * math.log(1 / 0.1)
    assert math.isclose(drift_check.psi(reference, np.arange(900.0, 1000.0)), expected, rel_tol=1e-9)
    rng = np.random.default_rng(0)
    assert drift_check.psi(rng.normal(0, 1, 5000), rng.normal(0, 1, 5000)) < 0.02
    assert drift_check.psi(rng.normal(0, 1, 5000), rng.normal(1, 1, 5000)) > drift_check.PSI_DRIFT


def test_auc_matches_known_values():
    assert drift_check.auc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) == 0.75
    assert drift_check.auc([1, 2, 3, 4], [0, 0, 1, 1]) == 1.0
    assert drift_check.auc([4, 3, 2, 1], [0, 0, 1, 1]) == 0.0
    assert drift_check.auc([1, 1, 1, 1], [0, 1, 0, 1]) == 0.5


def test_split_masks_exact_and_random():
    rng = np.random.default_rng(0)
    masks, exact = drift_check.split_masks(3, 2, rng)
    assert exact and masks.shape == (10, 5) and len({m.tobytes() for m in masks}) == 10
    assert masks[0].tolist() == [False, False, False, True, True] and (masks.sum(axis=1) == 2).all()
    masks, exact = drift_check.split_masks(15, 15, rng, permutations=50)
    assert not exact and masks.shape == (51, 30) and (masks.sum(axis=1) == 15).all()


def test_vectorised_ks_matches_ks_2samp_with_ties():
    rng = np.random.default_rng(3)
    values = np.round(rng.normal(0, 1, 300), 1)  # many ties
    masks = rng.random((20, 300)) < 0.4
    out = drift_check.ks_d_under_splits(values, masks, chunk=7)
    for row, mask in zip(out, masks):
        assert math.isclose(row, drift_check.ks_2samp(values[mask], values[~mask])[0], abs_tol=1e-12)


def test_shuffle_p_counts_the_observed_split():
    assert drift_check.shuffle_p([5, 1, 2, 3]) == 0.25
    assert drift_check.shuffle_p([1, 5, 2, 1]) == 1.0


def test_domain_check_separates_only_real_shifts():
    rng = np.random.default_rng(4)
    owner = np.repeat(np.arange(12), 30)
    is_current = owner >= 6
    same = drift_check.domain_check(rng.normal(0, 1, (360, 22)), is_current, owner)
    assert same["auc"] < drift_check.AUC_CHANGING and same["level"] == "Stable"
    shifted = rng.normal(0, 1, (360, 22))
    shifted[is_current, 5] += 2.0
    found = drift_check.domain_check(shifted, is_current, owner)
    assert found["auc"] > 0.8 and found["level"] == "Drift Detected"  # ideal AUC for a 2-SD shift is about 0.92
    assert found["top_features"][0] == {"feature": drift_check.FEATURES[5], "direction": "higher",
                                        "weight": found["top_features"][0]["weight"]}


def test_baseline_slope_follows_rest_level_and_ignores_noise_and_exercise():
    rng = np.random.default_rng(5)
    time = np.arange(0, 120, 0.01)
    bends = 40 * np.clip(np.sin(2 * np.pi * time / 3), 0, None)  # exercise on top of the baseline
    z = np.column_stack([10 * time / 60 + bends, bends, -5 * time / 60 + bends])
    assert np.allclose(drift_check.baseline_slope(time, z), [10, 0, -5], atol=0.3)
    noisy = z + rng.normal(0, 3, z.shape) * (1 + time / 120)[:, None]  # noise that grows over time
    assert np.allclose(drift_check.baseline_slope(time, noisy), [10, 0, -5], atol=0.5)
    assert drift_check.baseline_slope(time[:500], z[:500]) == [0.0, 0.0, 0.0]  # too short to judge


# ------------------------------------------------------------------ generator

def test_generator_changes_only_knee_resistance_and_stays_valid(release, tmp_path):
    original = session_csv(3)
    drifted = make_drift_csv.transform(original, "sensor-drift", 20.0)
    before = list(csv.reader(io.StringIO(original.decode())))
    after = list(csv.reader(io.StringIO(drifted.decode())))
    assert len(before) == len(after) and before[:7] == after[:7]
    sensors = {3, 4, 5, 13, 14, 15}
    for old, new in zip(before[7:], after[7:]):
        assert [v for i, v in enumerate(old) if i not in sensors] == [v for i, v in enumerate(new) if i not in sensors]
    assert float(after[-1][3]) > float(before[-1][3]) * 1.15  # ~1 minute at 20 %/min
    assert drifted.endswith(b"\r\n")
    # Gain 1 is a no-op; the drifted file still passes the app's own validation.
    unchanged = make_drift_csv.transform(original, "sensitivity", 1.0)
    assert [float(r[4]) for r in list(csv.reader(io.StringIO(unchanged.decode())))[7:]] == \
           [float(r[4]) for r in before[7:]]
    (tmp_path / "d.csv").write_bytes(drifted)
    settings = drift_check.runtime_settings(True)
    bundle = drift_check.admit_release(release, settings, smoke=False)
    result = drift_check.analyse([tmp_path / "d.csv"], bundle, settings)
    assert result["rejected_files"] == {} and len(result["labels"]) > 0


def test_generator_cli_on_folder(tmp_path):
    write_set(tmp_path / "in", [1, 2])
    assert make_drift_csv.main([str(tmp_path / "in"), str(tmp_path / "out"), "--scenario", "noise"]) == 0
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["s1_SIMULATED_noise.csv", "s2_SIMULATED_noise.csv"]


# ------------------------------------------------------------------ end to end

def check(release, tmp_path, reference, current, *extra):
    code = drift_check.main(["--release", str(release), "--reference", str(reference), "--current", str(current),
                             "--json", str(tmp_path / "r.json"), "--html", str(tmp_path / "r.html"),
                             "--allow-test-release", *extra])
    return code, json.loads((tmp_path / "r.json").read_text())


def levels(report):
    return {c["key"]: c["level"] for c in report["checks"]}


def test_clean_data_shows_no_drift(release, tmp_path):
    code, report = check(release, tmp_path, write_set(tmp_path / "ref", range(0, 6)),
                         write_set(tmp_path / "cur", range(100, 106)), "--title", "Clean")
    assert report["enough_data"] and report["reference"]["recordings"] == 6
    assert report["method"]["exact"] and report["method"]["splits"] == 924  # every split of 12 recordings
    assert code == 0 and report["verdict"] == "Stable", report["checks"]
    assert set(levels(report).values()) == {"Stable"} and report["drifted_features"] == []
    page = (tmp_path / "r.html").read_text()
    assert "No drift" in page and "<h1>Clean</h1>" in page


def test_sensor_drift_is_flagged_on_level_features_and_creep(release, tmp_path):
    code, report = check(release, tmp_path, write_set(tmp_path / "ref", range(0, 6)),
                         write_set(tmp_path / "cur", range(100, 106), "sensor-drift", 30.0))
    assert code == 1 and report["verdict"] == "Drift Detected" and report["drift_detected"]
    assert {"lateral_p10", "central_p10", "medial_p10"} <= set(report["drifted_features"])
    assert levels(report)["sensors"] == "Drift Detected"
    assert 20 < report["sensors"]["creep_change_pct_per_min"] < 40  # 30 %/min was added
    assert "What to do" in (tmp_path / "r.html").read_text()


def test_sensitivity_change_is_flagged_without_creep(release, tmp_path):
    code, report = check(release, tmp_path, write_set(tmp_path / "ref", range(0, 6)),
                         write_set(tmp_path / "cur", range(100, 106), "sensitivity", 1.5))
    assert code == 1 and {"lateral_std", "lateral_range"} <= set(report["drifted_features"])
    assert levels(report)["sensors"] == "Stable"


def test_rejected_uploads_raise_an_alert(release, tmp_path):
    current = write_set(tmp_path / "cur", range(100, 106))
    for index in range(3):
        (current / f"broken{index}.csv").write_bytes(b"not a brace recording")
    code, report = check(release, tmp_path, write_set(tmp_path / "ref", range(0, 6)), current)
    assert report["current"]["rejected_files"] == {"CSV_INVALID": 3}
    assert levels(report)["rejections"] == "Drift Detected" and code == 1  # 0 % -> 33 % of files


def fake_set(rng, recordings, shift=0.0):
    segments = 10
    recs = [{"file": f"r{i}.csv", "creep": 0.0, "noise": 0.1,
             "sides": {"L": {"rest_level_ohm": [80.0, 40.0, 60.0]}}} for i in range(recordings)]
    return {"files": recordings, "rejected_files": {}, "features": rng.normal(shift, 1, (recordings * segments, 22)),
            "labels": ["heel_slide"] * (recordings * segments),
            "recording_of_segment": np.repeat(np.arange(recordings), segments), "recordings": recs}


def test_too_little_data_is_reported_not_flagged():
    rng = np.random.default_rng(0)
    report = drift_check.compare(fake_set(rng, 3), fake_set(rng, 3, shift=10.0))
    assert not report["enough_data"] and report["verdict"] == "Not enough data" and not report["drift_detected"]
    assert all(row["ks_d"] == 1.0 and row["level"] == "Stable" for row in report["features"])
    assert "Not enough data" in drift_check.html_report(report, "test")


def test_release_is_required(tmp_path):
    write_set(tmp_path / "x", [0])
    assert drift_check.main(["--release", str(tmp_path / "missing"), "--reference", str(tmp_path / "x"),
                             "--current", str(tmp_path / "x")]) == 2


def test_demo_builds_four_reports_and_an_index(release, tmp_path):
    monitoring = tmp_path / "mon"
    write_set(monitoring / "reference_test_half", range(0, 6))
    write_set(monitoring / "current_test_half", range(100, 106))
    write_set(monitoring / "reference_validation", range(200, 206))
    assert drift_demo.main(["--release", str(release), "--monitoring", str(monitoring), "--out", str(tmp_path / "out"),
                            "--permutations", "199", "--allow-test-release"]) == 0
    verdicts = {key: json.loads((tmp_path / "out" / f"{key}.json").read_text())["verdict"] for key in "ABCD"}
    assert verdicts["A"] == "Stable" and verdicts["B"] == "Drift Detected"
    index = (tmp_path / "out" / "index.html").read_text()
    assert all(f'href="{key}.html"' in index for key in "ABCD") and "SIMULATED" in index
    weeks = [json.loads((tmp_path / "out" / f"T{week}.json").read_text()) for week in range(1, 8)]
    assert [w["period"] for w in weeks] == [f"Week {week}" for week in range(1, 8)]
    assert {w["series"] for w in weeks} == {drift_demo.SERIES}
    assert weeks[0]["verdict"] == "Stable" and weeks[-1]["verdict"] == "Stable"  # new brace, replaced brace
    assert "Drift Detected" in [w["verdict"] for w in weeks] and 'href="T5.html"' in index


def test_empty_input_folder_is_an_error_not_drift(release, tmp_path):
    (tmp_path / "empty").mkdir()
    write_set(tmp_path / "ref", range(0, 6))
    assert drift_check.main(["--release", str(release), "--reference", str(tmp_path / "ref"),
                             "--current", str(tmp_path / "empty"), "--allow-test-release"]) == 2


def test_plain_summary_names_the_alerts_and_first_action(release, tmp_path):
    _, report = check(release, tmp_path, write_set(tmp_path / "ref", range(0, 6)),
                      write_set(tmp_path / "cur", range(100, 106), "sensor-drift", 30.0))
    assert report["summary"].startswith(f"{sum(c['level'] != 'Stable' for c in report['checks'])} of 6 checks")
    assert "sensor health" in report["summary"] and "First step:" in report["summary"]


def test_current_files_already_in_the_reference_are_left_out(release, tmp_path):
    reference = write_set(tmp_path / "ref", range(0, 6))
    current = write_set(tmp_path / "cur", range(100, 106))
    (current / "copy.csv").write_bytes((reference / "s0.csv").read_bytes())
    _, report = check(release, tmp_path, reference, current)
    assert report["current"]["skipped_in_reference"] == 1 and report["current"]["files"] == 6
    assert "left out because they are also in the reference" in (tmp_path / "r.html").read_text()
    assert report["demo"] is False


def test_demo_adds_sicker_patients_when_recordings_carry_severity(release, tmp_path):
    monitoring = tmp_path / "demo" / "mon"
    for half, offset in (("reference_test_half", 0), ("current_test_half", 100)):
        folder = write_set(monitoring / half, range(offset, offset + 9))
        for index, path in enumerate(sorted(folder.glob("*.csv"))):
            path.rename(folder / f"V23{'BMS'[index % 3]}{offset + index:05d}.csv")
    rows = drift_demo.scenarios(monitoring)
    assert [row[0] for row in rows] == ["A", "B", "C", "D", "E"]
    assert len(list((monitoring / "reference_milder").glob("*.csv"))) == 12
    assert len(list((monitoring / "current_severe").glob("*.csv"))) == 6
    assert drift_demo.GROUPS["E"] == "model" and drift_demo.GROUPS["B"] == "brace"
    (tmp_path / "demo" / "per_recording_summary.csv").write_text(
        "recording,accuracy_on_answered,sit_to_stand_true,sit_to_stand_counted\n"
        "V23B00000.csv,0.95,10,6\nV23S00002.csv,0.90,10,3\n", encoding="utf-8")
    assert drift_demo.answer_key_note(monitoring) == "Sit-to-stands recognised fell from 60 to 30 out of 100."


def test_demo_skips_sicker_patients_without_severity_names(tmp_path):
    write_set(tmp_path / "reference_test_half", range(0, 6))
    assert [row[0] for row in drift_demo.scenarios(tmp_path)] == ["A", "B", "C", "D"]
