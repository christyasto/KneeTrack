"""Hand-checkable synthetic signals/trees. These are NOT trained models."""
import csv
import io
from pathlib import Path

from knee_demo.bundle import (adapter_code_hash, artifact_hashes, code_hashes, export_models, run_parity, runtime_versions)
from knee_demo.common import digest_json, sha256_file, write_atomic, write_json
from knee_demo.raw import RAW_HEADER
from knee_demo.schemas import FEATURES


def raw_csv(newline="\r\n", bom=False, final_newline=True, negative_only=False):
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator=newline)
    for row in [["Device Information", "SYNTHETIC TEST ONLY"],
                ["LEFT Knee Device", "TEST L", "LEFT Thigh Device", "TEST LT"],
                ["LEFT Device Address", "synthetic"],
                ["RIGHT Knee Device", "TEST R", "RIGHT Thigh Device", "TEST RT"],
                ["RIGHT Device Address", "synthetic"], [], RAW_HEADER]:
        writer.writerow(row)
    for index in range(25):
        time = index / 4
        excursion = 0 if negative_only else max(0, 20 - abs(time - 2) * 20)
        values = [100 + excursion * ratio for ratio in [.5, 1, 1.5]]
        stamp = "2026-11-15T00:00:00+00:00"
        knee = ["LEFT", stamp, str(index * 250), *map(str, values), "1", "0", "0", "0"]
        right = ["RIGHT", stamp, str(index * 250 + 10000), *map(str, values), "1", "0", "0", "0"]
        thigh = ["LEFT THIGH", stamp, str(index * 250 + 20000), "1", "0", "0", "0", "0", "0", "9.8"]
        right_thigh = ["RIGHT THIGH", stamp, str(index * 250 + 30000), "1", "0", "0", "0", "0", "0", "9.8"]
        writer.writerow(knee + right + [str(time), str(time)] + thigh + right_thigh + [str(time), str(time)])
    text = output.getvalue()
    if not final_newline:
        text = text[:-len(newline)]
    return (("\ufeff" if bom else "") + text).encode("utf-8")


def profile():
    signals = [f"{side}.knee.{name}" for side in ["L", "R"] for name in ["arduino_ms", "lateral", "central", "medial"]]
    return {
        "version": "textile_cycles_v1", "protocol": "static4ml_initial_rest", "evidence_ref": "synthetic_test",
        "required_sides": ["L", "R"],
        "required_signals_by_stage": {stage: list(signals) for stage in ["calibration", "segmentation", "features", "inference"]},
        "units": "ohm", "calibration_window_s": 1.0, "calibration_max_cv": .1,
        "min_samples": 10, "min_duration_s": 3.0, "min_rate_hz": 3.0, "max_rate_hz": 5.0,
        "max_missing_fraction": .2, "max_discarded_fraction": .2, "max_gap_s": .6, "reset_backtrack_s": 2.0,
        "smoothing_samples": 1, "prominence_percent": 10.0, "min_rep_duration_s": 1.0, "max_rep_duration_s": 3.0,
        "background_window_s": 1.0, "min_segment_samples": 3, "allow_zero_segments": True,
        "regression_feature_ranges": [[-1e6, 1e6] for _ in FEATURES],
    }


def leaf_tree(value):
    return {"children_left": [-1], "children_right": [-1], "feature_index": [-1],
            "threshold": [None], "leaf_value": [value]}


def split_tree(negative, positive):
    return {"children_left": [1, -1, -1], "children_right": [2, -1, -1], "feature_index": [9, -1, -1],
            "threshold": [10.0, None, None], "leaf_value": [None, negative, positive]}


def expected_fixture():
    # Triangle z=[0,5,10,15,20,15,10,5,0] on t=1..3:
    # variance=1100/9-(80/9)^2; p10=0; p90=16; abs slope=20; symmetric endpoints.
    variance = 1100 / 9 - (80 / 9) ** 2
    triangle = []
    for ratio in [.5, 1, 1.5]:
        triangle.extend([round(variance ** .5 * ratio, 9), 0.0, 16.0 * ratio, 20.0 * ratio, 20.0 * ratio, 0.0])
    triangle += [1.0, 1.0, 1.0, 2.0]
    constant = [0.0] * 21 + [1.0]
    items, features, rows = [], [], []
    for side in ["L", "R"]:
        for start, end, kind in [(0., 1., "background_window"), (1., 3., "repetition_candidate"),
                                  (3., 4., "background_window"), (4., 5., "background_window"), (5., 6., "background_window")]:
            ordinal = len(items) + 1
            identifier = f"S{ordinal:05d}"
            item = {"segment_id": identifier, "ordinal": ordinal, "side": side, "segment_kind": kind,
                    "start_s": start, "end_s": end, "duration_s": end - start}
            candidate = kind == "repetition_candidate"
            items.append(item)
            features.append(triangle[:] if candidate else constant[:])
            rows.append({**item,
                "exercise": {"status": "predicted", "label": "heel_slide" if candidate else "none_detected",
                             "probabilities": {"heel_slide": .9 if candidate else 0.0,
                                               "seated_knee_extension": .05 if candidate else 0.0,
                                               "sit_to_stand": .025 if candidate else 0.0,
                                               "none_detected": .025 if candidate else 1.0},
                             "probabilities_calibrated": False},
                "flexion": {"status": "predicted" if candidate else "abstained", "target": "peak_flexion_deg",
                            "value_deg": 80.0 if candidate else None, "training_population": "healthy", "target_provenance": "simulated"},
                "warnings": [{"code":"SIMULATED_TARGET","message":"Estimate uses simulated training targets.",
                              "side":side,"segment_id":identifier,"count":None}] if candidate else []})
    return items, features, rows


def build_test_release(root, settings):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    write_atomic(root / "synthetic.csv", raw_csv())
    write_atomic(root / "evidence.txt", b"TEST ONLY. Handwritten trees and artificial thresholds; no training or scientific validation.")
    config = profile()
    items, features, segments = expected_fixture()
    bundle = {
        "format_version": "knee_rf_pair_v2", "bundle_id": "TEST_ONLY_handwritten_forests",
        "feature_schema_version": "textile_features_v1", "feature_order": FEATURES[:],
        "classifier": {"algorithm":"random_forest_classifier_v1","n_features":22,
                       "classes":["heel_slide","seated_knee_extension","sit_to_stand","none_detected"],
                       "trees":[split_tree([0.,0.,0.,1.],[1.,0.,0.,0.]),split_tree([0.,0.,0.,1.],[.8,.1,.05,.05])]},
        "regressor": {"algorithm":"random_forest_min_rom_regressor_v1","n_features":22,"target":"peak_flexion_deg","units":"degrees",
                      "outputs":["min_angle_deg","raw_rom_deg"],"postprocessing":"mean_minimum_plus_nonnegative_mean_rom_v1",
                      "training_population":"healthy","target_provenance":"simulated","trees":[leaf_tree([10.,60.]),leaf_tree([20.,70.])]},
        "preprocessing": config,
        "decision_policy": {"version":"mean_leaf_probability_v1","thresholds":[.6,.6,.6,.6],
                            "min_probability_gap":.1,"tie_policy":"abstain","probabilities_calibrated":False,"evidence_ref":"synthetic_test"},
        "provenance": {"source_commit":"TEST_ONLY_not_a_training_run","adapter_code_hash":adapter_code_hash(),
                       "training_implementation":"manual_numpy_forest","training_evidence_ref":"synthetic_test",
                       "preprocessing_hash":digest_json(config),"feature_hash":digest_json(FEATURES),
                       "runtime_versions":runtime_versions(),"seeds":[0],
                       "healthy_inclusion_definition":"TEST ONLY: a schema fixture, not a verified healthy cohort.",
                       "target_derivation":"TEST ONLY: handwritten minimum/ROM vectors; peak is 15+65=80 degrees.",
                       "participant_splits":{"train":["synthetic_A"],"validation":["synthetic_B"],"test":["synthetic_C"]},
                       "synthetic_family_splits":{"train":["family_A"],"validation":["family_B"],"test":["family_C"]},
                       "negative_types":["walking","rest","transition"],"negative_evidence_ref":"synthetic_test",
                       "evaluation_evidence_ref":"synthetic_test",
                       "applicability":"TEST ONLY: handwritten models and synthetic signals. No clinical or model-quality evidence."},
        "parity":{"rtol":1e-7,"atol":1e-8,"startup_fixture_id":"triangle",
                  "fixtures":[{"id":"triangle","path":"synthetic.csv","sha256":sha256_file(root/"synthetic.csv"),
                               "purpose":"development","items":items,"features":features,"segments":segments}]}
    }
    export_models(bundle, root)
    hashes = artifact_hashes(root)
    completed = run_parity(bundle, root, settings)
    write_json(root / "full-parity.json", {"model_hashes":hashes,"code_hashes":code_hashes(),
                                          "runtime_versions":runtime_versions(),"fixtures":completed,"passed":True})
    write_json(root / "approval.json", {
        "release_id":bundle["bundle_id"],"approved_by":"automated test harness","approval_reference":"TEST ONLY; NOT SCIENTIFIC APPROVAL",
        "purpose":"automated_test","scientific_evidence_reviewed":False,
        "model_hashes":hashes,"code_hashes":code_hashes(),"runtime_versions":runtime_versions(),
        "preprocessing_hash":digest_json(config),"evidence_files":{"synthetic_test":{"path":"evidence.txt","sha256":sha256_file(root/"evidence.txt")}},
        "full_parity_sha256":sha256_file(root/"full-parity.json"),"image_reference":"TEST_ONLY_local_process"})
    return bundle

def transport_csv(target_bytes):
    """Artificial large numeric-padding fixture; not experimental participant data."""
    output=io.StringIO(newline="")
    rows=list(csv.reader(io.StringIO(raw_csv().decode())))
    template=rows[-1]
    for index in range(25,512):
        row=list(template)
        stamp=index*250
        row[2],row[12],row[24],row[34]=map(str,[stamp,stamp+10000,stamp+20000,stamp+30000])
        for column in [20,21,42,43]:row[column]=str(index/4)
        rows.append(row)
    csv.writer(output,lineterminator="\r\n").writerows(rows)
    remaining=target_bytes-len(output.getvalue().encode())
    if remaining<0:raise ValueError("Target is too small for this fixture")
    for row in rows[7:]:
        padding=min(60_000,remaining)
        row[4]="0"*padding+row[4]
        remaining-=padding
        if not remaining:break
    if remaining:raise ValueError("Target exceeds this fixture's bounded padding capacity")
    output=io.StringIO(newline="")
    csv.writer(output,lineterminator="\r\n").writerows(rows)
    data=output.getvalue().encode()
    assert len(data)==target_bytes
    return data


