"""Immutable summaries and API R5 results.csv. No re-inference on downloads."""
import csv
import io
import json

from .common import canonical, warning
from .schemas import CLASSES, Segment

CSV_COLUMNS = (
    "row_type,session_id,recorded_at,created_at,session_outcome,segment_id,segment_kind,side,ordinal,"
    "start_s,end_s,duration_s,exercise_status,exercise_label,exercise_probabilities_json,"
    "probabilities_calibrated,flexion_status,flexion_target,peak_flexion_deg,training_population,"
    "target_provenance,model_bundle_version,processing_version,feature_schema_version,warnings_json,"
    "summary_json,applicability"
).split(",")


def validate_segments(rows, limit=10_000):
    if len(rows) > limit:
        raise ValueError("Too many result segments")
    validated = [Segment.model_validate(row).model_dump() for row in rows]
    if [row["ordinal"] for row in validated] != list(range(1, len(rows) + 1)):
        raise ValueError("Result ordinal sequence")
    if len({(row["side"], row["segment_id"]) for row in validated}) != len(rows):
        raise ValueError("Duplicate result identities")
    ends = {}
    for row in validated:
        side = row["side"]
        if row["start_s"] < ends.get(side, 0) - 1e-8:
            raise ValueError("Overlapping per-side segments")
        ends[side] = row["end_s"]
    return validated


def summarize(rows, applicability, discarded=0, excluded=0):
    supported = [row for row in rows if row["exercise"]["status"] == "predicted"
                 and row["exercise"]["label"] in CLASSES[:3]]
    uncertain = sum(row["exercise"]["status"] == "abstained" for row in rows)
    groups = []
    for side in ["L", "R"]:
        for exercise in sorted(CLASSES[:3]):
            selected = [row for row in supported if row["side"] == side and row["exercise"]["label"] == exercise
                        and row["segment_kind"] == "repetition_candidate"]
            if not selected:
                continue
            values = [row["flexion"]["value_deg"] for row in selected if row["flexion"]["status"] == "predicted"]
            groups.append({"side": side, "exercise": exercise, "repetition_count": len(selected),
                           "summed_movement_time_s": sum(row["duration_s"] for row in selected),
                           "flexion": {"target": "peak_flexion_deg", "count": len(values),
                                       "min_deg": min(values) if values else None,
                                       "mean_deg": sum(values) / len(values) if values else None,
                                       "max_deg": max(values) if values else None}})
    return {
        "outcome": "exercise_detected" if supported else "uncertain" if uncertain or not rows else "none_detected",
        "groups": groups, "none_detected_segment_count": sum(row["exercise"]["label"] == "none_detected" for row in rows),
        "uncertain_segment_count": uncertain, "background_segment_count": sum(row["segment_kind"] == "background_window" for row in rows),
        "unclassified_repetition_count": sum(row["segment_kind"] == "repetition_candidate" and row["exercise"]["status"] == "abstained" for row in rows),
        "excluded_interval_count": excluded, "discarded_sample_count": discarded,
        "applicability": applicability, "counting_policy": "per_side_only",
        "movement_time_policy": "sum_of_included_repetition_durations",
    }


def session_warnings(rows, summary, existing):
    warnings = list(existing)
    if summary["outcome"] == "none_detected":
        warnings.append(warning("NONE_DETECTED", "No supported exercise was confidently detected.", count=len(rows)))
    elif summary["outcome"] == "uncertain":
        warnings.append(warning("UNCERTAIN", "No supported exercise could be confidently selected.",
                                count=summary["uncertain_segment_count"]))
    if not rows:
        warnings.append(warning("NO_ELIGIBLE_SEGMENTS", "The usable recording contains no eligible analysis window.", count=0))
    if any(row["flexion"]["target_provenance"] == "simulated" and row["flexion"]["status"] == "predicted" for row in rows):
        warnings.append(warning("SIMULATED_TARGET", "Flexion estimates use simulated training targets."))
    return warnings


def safe_text(value):
    if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r", "\n")):
        return "'" + value
    return value


def result_csv(session, rows, summary, warnings, metadata):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=CSV_COLUMNS, lineterminator="\r\n", extrasaction="raise")
    writer.writeheader()
    common = {
        "session_id": session["id"], "recorded_at": session["recorded_at"] or "",
        "created_at": session["created_at"], "session_outcome": summary["outcome"],
        "flexion_target": "peak_flexion_deg", "training_population": "healthy",
        "target_provenance": metadata["target_provenance"],
        "model_bundle_version": metadata["model_bundle_version"],
        "processing_version": metadata["processing_version"],
        "feature_schema_version": "textile_features_v1", "applicability": metadata["applicability"],
    }
    writer.writerow({key: safe_text(value) for key, value in
                     {**common, "row_type": "session", "warnings_json": canonical(warnings),
                      "summary_json": canonical(summary)}.items()})
    for row in rows:
        output = {**common, "row_type": "segment",
                  **{key: row[key] for key in ["segment_id", "segment_kind", "side", "ordinal", "start_s", "end_s", "duration_s"]},
                  "exercise_status": row["exercise"]["status"], "exercise_label": row["exercise"]["label"] or "",
                  "exercise_probabilities_json": canonical(row["exercise"]["probabilities"]) if row["exercise"]["probabilities"] is not None else "",
                  "probabilities_calibrated": str(row["exercise"]["probabilities_calibrated"]).lower(),
                  "flexion_status": row["flexion"]["status"],
                  "peak_flexion_deg": row["flexion"]["value_deg"] if row["flexion"]["value_deg"] is not None else "",
                  "warnings_json": canonical(row["warnings"]), "summary_json": ""}
        writer.writerow({key: safe_text(value) for key, value in output.items()})
    return buffer.getvalue().encode("utf-8")

