"""Two plain-data model artifacts; pair identity and external approval are mandatory."""
import io
import hashlib
import json
import math
import pickle
import pickletools
import platform
from pathlib import Path

import numpy as np

from .common import canonical, digest_json, read_json, sha256_file, write_atomic
from .forest import validate_forest
from .schemas import FEATURES, DecisionPolicy, Preprocessing, Provenance

MAX_PICKLE = 64 * 1024 * 1024
MODEL_FILES = {"classifier": "random_forest_classifier.pkl", "regressor": "random_forest_regressor.pkl"}
PAIR_VERSION = "knee_rf_pair_v2"
ARTIFACT_VERSION = "knee_rf_artifact_v2"
SHARED_FIELDS = {"bundle_id", "feature_schema_version", "feature_order", "preprocessing", "decision_policy", "provenance", "parity"}
CODE_FILES = ["schemas.py", "raw.py", "forest.py", "bundle.py", "exports.py"]
ALLOWED_OPCODES = {
    "PROTO", "FRAME", "STOP", "MARK", "POP", "POP_MARK", "DUP", "NONE", "NEWTRUE", "NEWFALSE",
    "INT", "BININT", "BININT1", "BININT2", "LONG", "LONG1", "LONG4", "FLOAT", "BINFLOAT",
    "UNICODE", "BINUNICODE", "SHORT_BINUNICODE", "BINUNICODE8",
    "EMPTY_LIST", "LIST", "APPEND", "APPENDS", "EMPTY_DICT", "DICT", "SETITEM", "SETITEMS",
    "PUT", "BINPUT", "LONG_BINPUT", "GET", "BINGET", "LONG_BINGET", "MEMOIZE",
}


class RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise ValueError("Pickle global resolution is prohibited")

    def persistent_load(self, pid):
        raise ValueError("Pickle persistent IDs are prohibited")


def plain_data(value, active=None, budget=None, depth=0):
    active = set() if active is None else active
    budget = [0] if budget is None else budget
    budget[0] += 1
    if budget[0] > 4_000_000 or depth > 70:
        raise ValueError("Decoded resource bound")
    if value is None or type(value) is bool:
        return
    if type(value) is int and value.bit_length() <= 64:
        return
    if type(value) is float and math.isfinite(value):
        return
    if type(value) is str and len(value.encode()) <= 65_536:
        return
    if type(value) not in (list, dict) or id(value) in active:
        raise ValueError("Only finite plain data without cycles are allowed")
    active.add(id(value))
    if type(value) is dict:
        if any(type(k) is not str for k in value):
            raise ValueError("Dictionary keys must be strings")
        for key, child in value.items():
            plain_data(key, active, budget, depth + 1)
            plain_data(child, active, budget, depth + 1)
    else:
        for child in value:
            plain_data(child, active, budget, depth + 1)
    active.remove(id(value))


def restricted_load(path, approved_sha256):
    path = Path(path)
    if not 1 <= path.stat().st_size <= MAX_PICKLE:
        raise ValueError("Model bytes do not match the externally approved hash/size")
    with path.open("rb") as handle:
        data = handle.read(MAX_PICKLE + 1)
    if not 1 <= len(data) <= MAX_PICKLE or hashlib.sha256(data).hexdigest() != approved_sha256:
        raise ValueError("Model bytes do not match the externally approved hash/size")
    last = None
    for count, (opcode, argument, position) in enumerate(pickletools.genops(data)):
        if count > 5_000_000 or opcode.name not in ALLOWED_OPCODES:
            raise ValueError("Prohibited pickle opcode/resource bound")
        last = (opcode.name, position)
    if last != ("STOP", len(data) - 1):
        raise ValueError("Trailing or incomplete pickle data")
    value = RestrictedUnpickler(io.BytesIO(data)).load()
    plain_data(value)
    validate_artifact(value)
    return value


def code_hashes():
    root = Path(__file__).parent
    return {name: sha256_file(root / name) for name in CODE_FILES}


def adapter_code_hash():
    return digest_json(code_hashes())


def runtime_versions():
    return {"python": platform.python_version(), "numpy": np.__version__}


def validate_bundle(bundle):
    plain_data(bundle)
    required = {"format_version", "bundle_id", "feature_schema_version", "feature_order", "classifier",
                "regressor", "preprocessing", "decision_policy", "provenance", "parity"}
    if type(bundle) is not dict or set(bundle) != required:
        raise ValueError("Invalid combined model-pair schema")
    if bundle["format_version"] != PAIR_VERSION or bundle["feature_schema_version"] != "textile_features_v1":
        raise ValueError("Unsupported bundle/feature version")
    if type(bundle["bundle_id"]) is not str or not 1 <= len(bundle["bundle_id"]) <= 100:
        raise ValueError("Missing immutable bundle identifier")
    if bundle["feature_order"] != FEATURES:
        raise ValueError("Incompatible feature order")
    validate_forest(bundle["classifier"], True)
    validate_forest(bundle["regressor"], False)
    Preprocessing.model_validate(bundle["preprocessing"])
    DecisionPolicy.model_validate(bundle["decision_policy"])
    provenance = Provenance.model_validate(bundle["provenance"])
    if provenance.feature_hash != digest_json(FEATURES) or provenance.preprocessing_hash != digest_json(bundle["preprocessing"]):
        raise ValueError("Embedded feature/config hash mismatch")
    parity = bundle["parity"]
    if type(parity) is not dict or set(parity) != {"rtol", "atol", "fixtures", "startup_fixture_id"}:
        raise ValueError("Declare parity fixtures/tolerances")
    if parity["rtol"] != 1e-7 or parity["atol"] != 1e-8:
        raise ValueError("This release freezes parity tolerances at 1e-7/1e-8")
    if not isinstance(parity["fixtures"], list) or not 1 <= len(parity["fixtures"]) <= 100:
        raise ValueError("Parity fixture count")
    ids = set()
    for fixture in parity["fixtures"]:
        required = {"id", "path", "sha256", "purpose", "items", "features", "segments"}
        if type(fixture) is not dict or set(fixture) != required or fixture["purpose"] != "development":
            raise ValueError("Only declared development golden fixtures are admitted")
        if fixture["id"] in ids:
            raise ValueError("Duplicate fixture id")
        ids.add(fixture["id"])
        if len(fixture["items"]) != len(fixture["features"]) or len(fixture["segments"]) != len(fixture["features"]):
            raise ValueError("Fixture shape mismatch")
    if parity["startup_fixture_id"] not in ids:
        raise ValueError("Startup fixture is missing")
    return bundle


def validate_artifact(artifact):
    plain_data(artifact)
    if type(artifact) is not dict or set(artifact) != SHARED_FIELDS | {"format_version", "artifact_kind", "model"}:
        raise ValueError("Invalid model artifact schema")
    if (artifact["format_version"] != ARTIFACT_VERSION or type(artifact["artifact_kind"]) is not str or
            artifact["artifact_kind"] not in MODEL_FILES):
        raise ValueError("Unsupported model artifact version/kind")
    validate_forest(artifact["model"], artifact["artifact_kind"] == "classifier")
    return artifact


def join_artifacts(artifacts):
    if type(artifacts) is not dict or set(artifacts) != set(MODEL_FILES):
        raise ValueError("Both named model artifacts are required")
    for role, artifact in artifacts.items():
        validate_artifact(artifact)
        if artifact["artifact_kind"] != role:
            raise ValueError("Model filename/kind mismatch")
    classifier, regressor = artifacts["classifier"], artifacts["regressor"]
    if any(classifier[key] != regressor[key] for key in SHARED_FIELDS):
        raise ValueError("Model pair identity or shared metadata mismatch")
    bundle = {"format_version": PAIR_VERSION, **{key: classifier[key] for key in SHARED_FIELDS},
              "classifier": classifier["model"], "regressor": regressor["model"]}
    return validate_bundle(bundle)


def artifact_hashes(root):
    return {filename: sha256_file(Path(root) / filename) for filename in MODEL_FILES.values()}


def load_models(root, approved_hashes):
    root = Path(root)
    if type(approved_hashes) is not dict or set(approved_hashes) != set(MODEL_FILES.values()):
        raise ValueError("Approve exactly the classifier and regressor hashes")
    if any(type(value) is not str or len(value) != 64 or any(c not in "0123456789abcdef" for c in value)
           for value in approved_hashes.values()):
        raise ValueError("Invalid approved model hashes")
    paths = {role: root / filename for role, filename in MODEL_FILES.items()}
    if any(path.is_symlink() or not path.is_file() for path in paths.values()):
        raise ValueError("Both model artifacts must be regular files")
    if not 1 <= sum(path.stat().st_size for path in paths.values()) <= MAX_PICKLE:
        raise ValueError("Combined model-pair byte bound")
    artifacts = {role: restricted_load(path, approved_hashes[MODEL_FILES[role]]) for role, path in paths.items()}
    return join_artifacts(artifacts)


def export_models(bundle, output_dir="."):
    """Colab helper: emit the two fixed filenames, containing only plain data."""
    validate_bundle(bundle)
    artifacts = {role: {"format_version": ARTIFACT_VERSION, "artifact_kind": role,
                       **{key: bundle[key] for key in SHARED_FIELDS}, "model": bundle[role]}
                 for role in MODEL_FILES}
    join_artifacts(artifacts)
    # Canonicalize nested dictionary order and aliasing before serialization.
    encoded = {role: pickle.dumps(json.loads(canonical(artifact)), protocol=4) for role, artifact in artifacts.items()}
    if sum(len(data) for data in encoded.values()) > MAX_PICKLE:
        raise ValueError("Combined model-pair byte bound")
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    for role, data in encoded.items():
        write_atomic(root / MODEL_FILES[role], data)
    return {role: str((root / filename).resolve()) for role, filename in MODEL_FILES.items()}


def artifact_json_schema():
    """Notebook interchange schema; runtime also enforces graph/cross-file invariants."""
    def tree_schema(outputs):
        return {"type": "object", "additionalProperties": False,
                "required": ["children_left", "children_right", "feature_index", "threshold", "leaf_value"],
                "properties": {
                    **{key: {"type": "array", "minItems": 1, "maxItems": 250000, "items": {"type": "integer"}}
                       for key in ["children_left", "children_right", "feature_index"]},
                    "threshold": {"type": "array", "minItems": 1, "maxItems": 250000,
                                  "items": {"type": ["number", "null"]}},
                    "leaf_value": {"type": "array", "minItems": 1, "maxItems": 250000,
                                   "items": {"anyOf": [{"type": "null"}, {"type": "array", "minItems": outputs,
                                              "maxItems": outputs, "items": {"type": "number"}}]}}}}
    classifier = {"algorithm": {"const": "random_forest_classifier_v1"}, "n_features": {"const": 22},
                  "classes": {"const": ["heel_slide", "seated_knee_extension", "sit_to_stand", "none_detected"]},
                  "trees": {"type": "array", "minItems": 1, "maxItems": 256, "items": tree_schema(4)}}
    regressor = {"algorithm": {"const": "random_forest_min_rom_regressor_v1"}, "n_features": {"const": 22},
                 "target": {"const": "peak_flexion_deg"}, "outputs": {"const": ["min_angle_deg", "raw_rom_deg"]},
                 "postprocessing": {"const": "mean_minimum_plus_nonnegative_mean_rom_v1"},
                 "units": {"const": "degrees"}, "training_population": {"const": "healthy"},
                 "target_provenance": {"enum": ["simulated", "reference_derived", "measured"]},
                 "trees": {"type": "array", "minItems": 1, "maxItems": 256, "items": tree_schema(2)}}
    properties = {"format_version": {"const": ARTIFACT_VERSION}, "artifact_kind": {"enum": list(MODEL_FILES)},
                  "bundle_id": {"type": "string", "minLength": 1, "maxLength": 100},
                  "feature_schema_version": {"const": "textile_features_v1"}, "feature_order": {"const": FEATURES},
                  "model": {"type": "object"}, "preprocessing": Preprocessing.model_json_schema(),
                  "decision_policy": DecisionPolicy.model_json_schema(), "provenance": Provenance.model_json_schema(),
                  "parity": {"type": "object", "additionalProperties": False,
                             "required": ["rtol", "atol", "fixtures", "startup_fixture_id"],
                             "properties": {"rtol": {"const": 1e-7}, "atol": {"const": 1e-8},
                                            "startup_fixture_id": {"type": "string"},
                                            "fixtures": {"type": "array", "minItems": 1, "maxItems": 100,
                                                         "items": {"type": "object"}}}}}
    return {"$schema": "https://json-schema.org/draft/2020-12/schema", "title": "R6 model artifact",
            "description": "Two fixed-name files. Cross-file equality, finite values, tree graphs and parity are also checked by bundle.py.",
            "type": "object", "additionalProperties": False, "required": list(properties), "properties": properties,
            "oneOf": [{"properties": {"artifact_kind": {"const": role},
                                      "model": {"type": "object", "additionalProperties": False,
                                                "required": list(head), "properties": head}}}
                      for role, head in [("classifier", classifier), ("regressor", regressor)]]}


def approved_file(root, relative, expected_hash):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or path.is_symlink() or not path.is_file() or sha256_file(path) != expected_hash:
        raise ValueError("Approved release file mismatch")
    return path


def compare_expected(actual, expected, rtol=1e-7, atol=1e-8):
    if type(expected) in (int, float) and type(expected) is not bool:
        if not isinstance(actual, (int, float)) or isinstance(actual, bool) or not np.isclose(actual, expected, rtol=rtol, atol=atol):
            raise ValueError("Parity numeric mismatch")
    elif type(expected) is dict:
        if type(actual) is not dict or set(actual) != set(expected):
            raise ValueError("Parity fields mismatch")
        for key in expected:
            compare_expected(actual[key], expected[key], rtol, atol)
    elif type(expected) is list:
        if type(actual) is not list or len(actual) != len(expected):
            raise ValueError("Parity array mismatch")
        for a, e in zip(actual, expected):
            compare_expected(a, e, rtol, atol)
    elif actual != expected:
        raise ValueError("Parity identity/status mismatch")


def run_parity(bundle, release_dir, settings, startup_only=False):
    from .raw import validate_and_segment, extract_features
    from .forest import predict_batch
    completed, both_heads = [], False
    for fixture in bundle["parity"]["fixtures"]:
        if startup_only and fixture["id"] != bundle["parity"]["startup_fixture_id"]:
            continue
        path = approved_file(release_dir, fixture["path"], fixture["sha256"])
        recording = validate_and_segment(path, bundle["preprocessing"], settings)
        batch = extract_features(recording, bundle["preprocessing"])
        compare_expected(batch.items, fixture["items"])
        compare_expected(batch.values.tolist(), fixture["features"])
        rows = predict_batch(batch, bundle)
        compare_expected(rows, fixture["segments"])
        actual_both = any(row["flexion"]["status"] == "predicted" for row in rows)
        both_heads = both_heads or actual_both
        if fixture["id"] == bundle["parity"]["startup_fixture_id"] and not actual_both:
            raise ValueError("Startup smoke must exercise both actual heads")
        completed.append(fixture["id"])
    if not both_heads:
        raise ValueError("Parity requires actual supported exercise and flexion predictions")
    return completed


def admit_release(release_dir, settings, smoke=True):
    """Trust the operator-owned approval file, never a hash supplied by an upload."""
    root = Path(release_dir)
    approval = read_json(root / "approval.json", 262_144)
    required = {"release_id", "approved_by", "approval_reference", "scientific_evidence_reviewed", "purpose",
                "model_hashes", "code_hashes", "runtime_versions", "preprocessing_hash",
                "evidence_files", "full_parity_sha256", "image_reference"}
    if set(approval) != required:
        raise ValueError("A complete external approval record is required")
    scientific = approval["purpose"] == "scientific_release" and approval["scientific_evidence_reviewed"] is True
    test_only = (approval["purpose"] == "automated_test" and approval["scientific_evidence_reviewed"] is False and
                 getattr(settings, "allow_test_release", False))
    if not (scientific or test_only):
        raise ValueError("A scientifically reviewed release is required; test fixtures are blocked in normal operation")
    if not approval["approved_by"] or not approval["approval_reference"] or not approval["image_reference"]:
        raise ValueError("Approval/release provenance missing")
    if approval["code_hashes"] != code_hashes() or approval["runtime_versions"] != runtime_versions():
        raise ValueError("Release code/runtime mismatch")
    bundle = load_models(root, approval["model_hashes"])
    if approval["release_id"] != bundle["bundle_id"]:
        raise ValueError("Approved release identity does not match the model pair")
    provenance = bundle["provenance"]
    if provenance["adapter_code_hash"] != adapter_code_hash() or provenance["runtime_versions"] != runtime_versions():
        raise ValueError("Training/serving adapter or numerical runtime mismatch")
    if approval["preprocessing_hash"] != digest_json(bundle["preprocessing"]):
        raise ValueError("Approved preprocessing mismatch")
    evidence = approval["evidence_files"]
    references = {bundle["preprocessing"]["evidence_ref"], bundle["decision_policy"]["evidence_ref"],
                  provenance["negative_evidence_ref"], provenance["evaluation_evidence_ref"], provenance["training_evidence_ref"]}
    if not references.issubset(evidence):
        raise ValueError("Scientific evidence references are unresolved")
    for entry in evidence.values():
        if set(entry) != {"path", "sha256"}:
            raise ValueError("Invalid evidence record")
        approved_file(root, entry["path"], entry["sha256"])
    for fixture in bundle["parity"]["fixtures"]:
        approved_file(root, fixture["path"], fixture["sha256"])
    report_path = approved_file(root, "full-parity.json", approval["full_parity_sha256"])
    report = read_json(report_path)
    if (report.get("model_hashes") != approval["model_hashes"] or report.get("code_hashes") != code_hashes() or
            report.get("runtime_versions") != runtime_versions() or report.get("passed") is not True or
            report.get("fixtures") != [f["id"] for f in bundle["parity"]["fixtures"]]):
        raise ValueError("Full release parity evidence is absent or stale")
    if smoke:
        run_parity(bundle, root, settings, startup_only=True)
    return bundle

