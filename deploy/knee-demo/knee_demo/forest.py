"""Reviewed NumPy random-forest inference over plain tree lists."""
import math
import numpy as np

from .common import AppError, warning
from .schemas import CLASSES, Segment

REGRESSION_OUTPUTS = ["min_angle_deg", "raw_rom_deg"]
PEAK_DERIVATION = "mean_minimum_plus_nonnegative_mean_rom_v1"


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate_forest(head, classifier):
    expected = {"algorithm", "n_features", "trees"}
    expected |= {"classes"} if classifier else {"target", "outputs", "postprocessing", "units", "training_population", "target_provenance"}
    if type(head) is not dict or set(head) != expected or type(head["n_features"]) is not int or head["n_features"] != 22:
        raise ValueError("Invalid forest schema")
    algorithm = "random_forest_classifier_v1" if classifier else "random_forest_min_rom_regressor_v1"
    if head["algorithm"] != algorithm:
        raise ValueError("Unsupported forest algorithm")
    if classifier and head["classes"] != CLASSES:
        raise ValueError("Four ordered classes are mandatory")
    if not classifier:
        if (head["target"], head["units"], head["training_population"]) != ("peak_flexion_deg", "degrees", "healthy"):
            raise ValueError("Incompatible regression target/population")
        if head["outputs"] != REGRESSION_OUTPUTS or head["postprocessing"] != PEAK_DERIVATION:
            raise ValueError("Declare ordered minimum/ROM outputs and the approved peak derivation")
        if head["target_provenance"] not in ("simulated", "reference_derived", "measured"):
            raise ValueError("Undeclared target provenance")
    trees = head["trees"]
    if type(trees) is not list or not 1 <= len(trees) <= 256:
        raise ValueError("Tree count bound")
    total = 0
    for tree in trees:
        keys = {"children_left", "children_right", "feature_index", "threshold", "leaf_value"}
        if type(tree) is not dict or set(tree) != keys or any(type(v) is not list for v in tree.values()):
            raise ValueError("Invalid tree columns")
        count = len(tree["children_left"])
        total += count
        if not count or total > 250_000 or any(len(v) != count for v in tree.values()):
            raise ValueError("Tree shape/resource bound")
        parents, visited = [0] * count, set()
        stack = [(0, 0)]
        while stack:
            index, depth = stack.pop()
            if index in visited or depth > 32:
                raise ValueError("Cycle/shared node or excessive tree depth")
            visited.add(index)
            left, right = tree["children_left"][index], tree["children_right"][index]
            feature, threshold = tree["feature_index"][index], tree["threshold"][index]
            value = tree["leaf_value"][index]
            if any(type(v) is not int for v in (left, right, feature)):
                raise ValueError("Indices must be integers, not booleans")
            if left == right == feature == -1:
                if threshold is not None:
                    raise ValueError("Leaf threshold must be null")
                if classifier:
                    if type(value) is not list or len(value) != 4 or any(not number(x) or not 0 <= x <= 1 for x in value):
                        raise ValueError("Invalid leaf probabilities")
                    if abs(sum(value) - 1) > 1e-8:
                        raise ValueError("Leaf probabilities must sum to one")
                elif type(value) is not list or len(value) != 2 or any(not number(x) for x in value):
                    raise ValueError("Regression leaf must hold two finite minimum/ROM values")
            else:
                if not (0 <= left < count and 0 <= right < count and left != right and
                        0 <= feature < 22 and number(threshold) and value is None):
                    raise ValueError("Invalid split node")
                for child in (left, right):
                    parents[child] += 1
                    if child == 0 or parents[child] != 1:
                        raise ValueError("Invalid tree parent graph")
                    stack.append((child, depth + 1))
        if len(visited) != count or parents[0] != 0 or any(n != 1 for n in parents[1:]):
            raise ValueError("Unreachable tree nodes")


def forest_mean(features, head, classifier):
    matrix = np.asarray(features, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != 22 or not len(matrix) or not np.isfinite(matrix).all():
        raise AppError("MODEL_RUNTIME_ERROR", "The model received an invalid feature matrix.", status=500)
    output = np.zeros((len(matrix), 4 if classifier else 2), dtype=np.float64)
    for tree in head["trees"]:
        # Bound traversal independently of model admission.
        for row, values in enumerate(matrix):
            index = 0
            for _ in range(34):
                feature = tree["feature_index"][index]
                if feature == -1:
                    output[row] += tree["leaf_value"][index]
                    break
                branch = "children_left" if values[feature] <= tree["threshold"][index] else "children_right"
                index = tree[branch][index]
            else:
                raise AppError("MODEL_RUNTIME_ERROR", "A model traversal exceeded its bound.", status=500)
    output /= len(head["trees"])
    if not np.isfinite(output).all():
        raise AppError("MODEL_RUNTIME_ERROR", "A model output is not finite.", status=500)
    return output


def peak_from_minimum_rom(raw_outputs):
    """Apply the declared conversion AFTER equal-weight forest averaging."""
    values = np.asarray(raw_outputs, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2 or not np.isfinite(values).all():
        raise AppError("MODEL_RUNTIME_ERROR", "The minimum/ROM model output is invalid.", status=500)
    with np.errstate(over="ignore", invalid="ignore"):
        peak = values[:, 0] + np.maximum(0.0, values[:, 1])
    if not np.isfinite(peak).all():
        raise AppError("MODEL_RUNTIME_ERROR", "The derived peak flexion is not finite.", status=500)
    return peak


def normalise_within_upload(values, kinds):
    """within_upload_repetition_zscore_v1: z-score each feature with the mean and population standard
    deviation of this upload's repetition candidates (all sides together); background windows use the same
    statistics. A feature that is constant over the candidates gets scale 1. With no candidates, the
    statistics come from all segments. Removes the per-session sensor offset (brace fit, R0 level)."""
    matrix = np.asarray(values, dtype=np.float64)
    reference = matrix[[kind == "repetition_candidate" for kind in kinds]]
    if not len(reference):
        reference = matrix
    mean, sd = reference.mean(axis=0), reference.std(axis=0)
    return (matrix - mean) / np.where(sd > 1e-12, sd, 1.0)


def predict_batch(batch, model_parameters):
    """Preserve identity/order. Abstention never hides a broken predictor."""
    if len(batch.items) != len(batch.values):
        raise AppError("MODEL_RUNTIME_ERROR", "Feature identity mismatch.", status=500)
    if not batch.items:
        return []
    policy = model_parameters["decision_policy"]
    config = model_parameters["preprocessing"]
    classifier_input = batch.values
    if config.get("classifier_normalisation", "none") == "within_upload_repetition_zscore_v1":
        classifier_input = normalise_within_upload(batch.values, [item["segment_kind"] for item in batch.items])
    probabilities = forest_mean(classifier_input, model_parameters["classifier"], True)
    provenance = model_parameters["regressor"]["target_provenance"]
    ranges = np.array(config["regression_feature_ranges"])
    segments, eligible_indices = [], []
    for index, (identity, values, scores) in enumerate(zip(batch.items, batch.values, probabilities)):
        ranking = np.argsort(-scores, kind="stable")
        first, second = int(ranking[0]), int(ranking[1])
        confident = (scores[first] >= policy["thresholds"][first] and
                     scores[first] - scores[second] >= policy["min_probability_gap"])
        label = CLASSES[first] if confident else None
        exercise = {
            "status": "predicted" if confident else "abstained", "label": label,
            "probabilities": {name: float(value) for name, value in zip(CLASSES, scores)} if confident else None,
            "probabilities_calibrated": False,
        }
        warnings = []
        eligible = confident and label in CLASSES[:3] and identity["segment_kind"] == "repetition_candidate"
        within_range = bool(np.all(values >= ranges[:, 0]) and np.all(values <= ranges[:, 1]))
        if eligible and not within_range:
            warnings.append(warning("OUTSIDE_TRAINING_RANGE", "Features are outside the declared healthy-model applicability range.",
                                    identity["side"], identity["segment_id"]))
        if identity["segment_kind"] == "background_window" and label in CLASSES[:3]:
            warnings.append(warning("REPETITION_BOUNDARY_UNCERTAIN", "Background windows are not counted as repetitions.",
                                    identity["side"], identity["segment_id"]))
        if eligible and within_range:
            eligible_indices.append(index)
        segments.append({**identity, "exercise": exercise,
                         "flexion": {"status": "abstained", "target": "peak_flexion_deg", "value_deg": None,
                                     "training_population": "healthy", "target_provenance": provenance},
                         "warnings": warnings})
    if eligible_indices:
        raw_outputs = forest_mean(batch.values[eligible_indices], model_parameters["regressor"], False)
        flexion_values = peak_from_minimum_rom(raw_outputs)
        for index, value in zip(eligible_indices, flexion_values):
            segment = segments[index]
            segment["flexion"].update(status="predicted", value_deg=float(value))
            if provenance == "simulated":
                segment["warnings"].append(warning("SIMULATED_TARGET", "Estimate uses simulated training targets.",
                                                   segment["side"], segment["segment_id"]))
    return [Segment.model_validate(row).model_dump() for row in segments]

