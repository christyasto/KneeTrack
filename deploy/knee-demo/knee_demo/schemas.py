"""Strict request and result contracts. Unknown request/config fields reject."""
import math
import re
from datetime import datetime, timezone
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

CLASSES = ["heel_slide", "seated_knee_extension", "sit_to_stand", "none_detected"]
FEATURES = [f"{channel}_{stat}" for channel in ["lateral", "central", "medial"]
            for stat in ["std", "p10", "p90", "range", "mean_abs_slope", "end_minus_start"]]
FEATURES += ["corr_lateral_central", "corr_lateral_medial", "corr_central_medial", "duration_s"]
Side = Literal["L", "R"]
Kind = Literal["repetition_candidate", "background_window"]
Label = Literal["heel_slide", "seated_knee_extension", "sit_to_stand", "none_detected"]
Status = Literal["predicted", "abstained"]
Number = Annotated[float, Field(allow_inf_nan=False)]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Login(StrictModel):
    username: Annotated[str, Field(min_length=1, max_length=100)]
    password: Annotated[str, Field(min_length=1, max_length=1024)]


class Descriptor(StrictModel):
    name: Annotated[str, Field(min_length=1, max_length=180)]
    size_bytes: Annotated[int, Field(ge=1, le=20_971_520)]
    sha256: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]

    @field_validator("name")
    @classmethod
    def safe_name(cls, value):
        if not value.lower().endswith(".csv") or any(c in value for c in "/\\:\x00\r\n"):
            raise ValueError("Use a CSV display name without a path")
        if any(ord(c) < 32 for c in value):
            raise ValueError("Control characters are not display names")
        return value


class CreateSession(StrictModel):
    recorded_at: str | None
    input_format: str
    file: Descriptor

    @field_validator("recorded_at")
    @classmethod
    def timestamp(cls, value):
        if value is None:
            return None
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if "T" not in value or parsed.tzinfo is None or parsed.utcoffset() is None:
                raise ValueError()
            return parsed.astimezone(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")
        except (ValueError, OverflowError):
            raise ValueError("Include a valid recording timestamp and timezone")


class Warning(StrictModel):
    code: str
    message: str
    side: Side | None
    segment_id: str | None
    count: Annotated[int, Field(ge=0)] | None


class Exercise(StrictModel):
    status: Status
    label: Label | None
    probabilities: dict[str, Number] | None
    probabilities_calibrated: bool

    @model_validator(mode="after")
    def consistency(self):
        if self.status == "abstained":
            if self.label is not None or self.probabilities is not None or self.probabilities_calibrated:
                raise ValueError("Abstention must have null label/probabilities")
        else:
            if self.label is None or self.probabilities is None or set(self.probabilities) != set(CLASSES):
                raise ValueError("Four probabilities are required")
            if any(not 0 <= x <= 1 for x in self.probabilities.values()):
                raise ValueError("Probability bounds")
            if abs(sum(self.probabilities.values()) - 1) > 1e-8:
                raise ValueError("Probability sum")
        return self




class Flexion(StrictModel):
    status: Status
    target: Literal["peak_flexion_deg"]
    value_deg: Number | None
    training_population: Literal["healthy"]
    target_provenance: Literal["simulated", "reference_derived", "measured"]

    @model_validator(mode="after")
    def consistency(self):
        if (self.status == "predicted") != (self.value_deg is not None):
            raise ValueError("Flexion status/value mismatch")
        return self


class Segment(StrictModel):
    segment_id: Annotated[str, Field(min_length=1, max_length=64)]
    side: Side
    ordinal: Annotated[int, Field(ge=1)]
    segment_kind: Kind
    start_s: Number
    end_s: Number
    duration_s: Number
    exercise: Exercise
    flexion: Flexion
    warnings: list[Warning]

    @model_validator(mode="after")
    def consistency(self):
        if self.start_s < 0 or self.end_s <= self.start_s:
            raise ValueError("Interval bounds")
        if not math.isclose(self.duration_s, self.end_s - self.start_s, rel_tol=1e-7, abs_tol=1e-8):
            raise ValueError("Duration mismatch")
        eligible = (self.segment_kind == "repetition_candidate" and
                    self.exercise.status == "predicted" and self.exercise.label in CLASSES[:3])
        if self.flexion.status == "predicted" and not eligible:
            raise ValueError("Ineligible regression")
        return self


class Preprocessing(StrictModel):
    # textile_cycles_v1: valley-peak-valley cycles on the central channel (original adapter).
    # textile_activity_v1: a repetition is a burst of signal change on any channel between still periods;
    # it reads activity_threshold_pct_per_s and activity_merge_gap_s, and ignores prominence_percent.
    version: Literal["textile_cycles_v1", "textile_activity_v1"]
    # Optional classifier input step. within_upload_repetition_zscore_v1 z-scores each feature over the
    # upload's repetition candidates before the classifier (the regressor always sees unscaled features).
    classifier_normalisation: Literal["none", "within_upload_repetition_zscore_v1"] = "none"
    activity_threshold_pct_per_s: Annotated[Number, Field(gt=0)] | None = None
    activity_merge_gap_s: Annotated[Number, Field(ge=0)] | None = None
    protocol: Literal["static4ml_initial_rest"]
    evidence_ref: str
    required_sides: list[Side]
    required_signals_by_stage: dict[str, list[str]]
    units: Literal["ohm"]
    calibration_window_s: Annotated[Number, Field(gt=0)]
    calibration_max_cv: Annotated[Number, Field(gt=0)]
    min_samples: Annotated[int, Field(ge=3, le=100_000)]
    min_duration_s: Annotated[Number, Field(gt=0)]
    min_rate_hz: Annotated[Number, Field(gt=0)]
    max_rate_hz: Annotated[Number, Field(gt=0)]
    max_missing_fraction: Annotated[Number, Field(ge=0, lt=1)]
    max_discarded_fraction: Annotated[Number, Field(ge=0, lt=1)]
    max_gap_s: Annotated[Number, Field(gt=0)]
    reset_backtrack_s: Annotated[Number, Field(gt=0)]
    smoothing_samples: Annotated[int, Field(ge=1, le=1001)]
    prominence_percent: Annotated[Number, Field(gt=0)]
    min_rep_duration_s: Annotated[Number, Field(gt=0)]
    max_rep_duration_s: Annotated[Number, Field(gt=0)]
    background_window_s: Annotated[Number, Field(gt=0)]
    min_segment_samples: Annotated[int, Field(ge=3, le=100_000)]
    allow_zero_segments: bool
    regression_feature_ranges: list[list[Number]]

    @model_validator(mode="after")
    def complete_profile(self):
        if not self.required_sides or len(set(self.required_sides)) != len(self.required_sides):
            raise ValueError("Declare unique required sides")
        required = sorted(f"{side}.knee.{name}" for side in self.required_sides
                          for name in ["arduino_ms", "lateral", "central", "medial"])
        stages = {"calibration", "segmentation", "features", "inference"}
        if set(self.required_signals_by_stage) != stages:
            raise ValueError("Declare every pipeline stage")
        if any(sorted(value) != required for value in self.required_signals_by_stage.values()):
            raise ValueError("This textile adapter requires the declared knee streams; IMU pipelines need another adapter version")
        if self.max_rate_hz <= self.min_rate_hz or self.max_rep_duration_s <= self.min_rep_duration_s:
            raise ValueError("Invalid ordered limits")
        if self.smoothing_samples % 2 != 1:
            raise ValueError("Smoothing width must be odd")
        activity = [self.activity_threshold_pct_per_s, self.activity_merge_gap_s]
        if (self.version == "textile_activity_v1") != all(value is not None for value in activity):
            raise ValueError("textile_activity_v1 needs both activity settings; textile_cycles_v1 takes neither")
        if self.version == "textile_cycles_v1" and any(value is not None for value in activity):
            raise ValueError("textile_cycles_v1 takes no activity settings")
        if len(self.regression_feature_ranges) != 22 or any(len(p) != 2 or p[1] < p[0] for p in self.regression_feature_ranges):
            raise ValueError("Declare 22 regression applicability ranges")
        return self


class DecisionPolicy(StrictModel):
    version: Literal["mean_leaf_probability_v1"]
    thresholds: list[Number]
    min_probability_gap: Annotated[Number, Field(gt=0, le=1)]
    tie_policy: Literal["abstain"]
    probabilities_calibrated: Literal[False]
    evidence_ref: str

    @field_validator("thresholds")
    @classmethod
    def thresholds_valid(cls, value):
        if len(value) != 4 or any(not 0 <= x <= 1 for x in value):
            raise ValueError("Four bounded thresholds required")
        return value


class Provenance(StrictModel):
    source_commit: str
    training_implementation: Literal["manual_numpy_forest"]
    training_evidence_ref: Annotated[str, Field(min_length=1)]
    adapter_code_hash: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
    preprocessing_hash: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
    feature_hash: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
    runtime_versions: dict[str, str]
    seeds: list[int]
    healthy_inclusion_definition: Annotated[str, Field(min_length=10)]
    target_derivation: Annotated[str, Field(min_length=10)]
    participant_splits: dict[str, list[str]]
    synthetic_family_splits: dict[str, list[str]]
    negative_types: list[str]
    negative_evidence_ref: str
    evaluation_evidence_ref: str
    applicability: Annotated[str, Field(min_length=10, max_length=2000)]

    @model_validator(mode="after")
    def splits(self):
        for split in [self.participant_splits, self.synthetic_family_splits]:
            if set(split) != {"train", "validation", "test"}:
                raise ValueError("Declare train/validation/test provenance")
            groups = list(split.values())
            if any(len(x) != len(set(x)) for x in groups):
                raise ValueError("Duplicate split member")
            if any(set(groups[i]) & set(groups[j]) for i in range(3) for j in range(i)):
                raise ValueError("Participant/synthetic-family leakage")
        if not {"walking", "rest", "transition"}.issubset(self.negative_types):
            raise ValueError("Representative negatives are required")
        return self



# Public response types are also used to generate a complete OpenAPI contract.
from typing import Generic, TypeVar

T = TypeVar("T")


class Page(StrictModel, Generic[T]):
    items: list[T]
    next_cursor: str | None


class Identity(StrictModel):
    user_id: str
    role: Literal["patient", "physiotherapist"]
    patient_id: str | None
    display_name: str
    csrf_token: str


class Patient(StrictModel):
    patient_id: str
    display_name: str


class ErrorValue(StrictModel):
    code: str
    message: str
    request_id: str
    retryable: bool
    details: dict[str, str | int]


class FlexionAggregate(StrictModel):
    target: Literal["peak_flexion_deg"]
    count: Annotated[int, Field(ge=0)]
    min_deg: Number | None
    mean_deg: Number | None
    max_deg: Number | None

    @model_validator(mode="after")
    def null_statistics(self):
        values = [self.min_deg, self.mean_deg, self.max_deg]
        if self.count == 0 and any(value is not None for value in values):
            raise ValueError("Empty flexion groups require null statistics")
        if self.count > 0 and any(value is None for value in values):
            raise ValueError("Invalid flexion statistics")
        if self.count > 0:
            low = self.mean_deg < self.min_deg and not math.isclose(self.mean_deg,self.min_deg,rel_tol=1e-12,abs_tol=1e-12)
            high = self.mean_deg > self.max_deg and not math.isclose(self.mean_deg,self.max_deg,rel_tol=1e-12,abs_tol=1e-12)
            if low or high:
                raise ValueError("Invalid flexion statistics")
        return self


class SummaryGroup(StrictModel):
    side: Side
    exercise: Label
    repetition_count: Annotated[int, Field(ge=1)]
    summed_movement_time_s: Annotated[Number, Field(gt=0)]
    flexion: FlexionAggregate

    @model_validator(mode="after")
    def supported_only(self):
        if self.exercise == "none_detected" or self.flexion.count > self.repetition_count:
            raise ValueError("Invalid exercise aggregate")
        return self


class Summary(StrictModel):
    outcome: Literal["exercise_detected", "uncertain", "none_detected"]
    groups: list[SummaryGroup]
    none_detected_segment_count: Annotated[int, Field(ge=0)]
    uncertain_segment_count: Annotated[int, Field(ge=0)]
    background_segment_count: Annotated[int, Field(ge=0)]
    unclassified_repetition_count: Annotated[int, Field(ge=0)]
    excluded_interval_count: Annotated[int, Field(ge=0)]
    discarded_sample_count: Annotated[int, Field(ge=0)]
    applicability: str
    counting_policy: Literal["per_side_only"]
    movement_time_policy: Literal["sum_of_included_repetition_durations"]


class FileResource(StrictModel):
    id: str
    kind: Literal["results_csv"]
    name: Literal["results.csv"]
    size_bytes: Annotated[int, Field(ge=1, le=20_971_520)]
    sha256: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
    media_type: Literal["text/csv; charset=utf-8"]
    created_at: str
    download_path: str


class SessionResource(StrictModel):
    id: str
    owner_patient_id: str
    recorded_at: str | None
    created_at: str
    status: Literal["draft","uploading","upload_failed","verifying","processing","ready","rejected","failed","expired"]
    input_format: Literal["raw_brace_csv_v1"]
    expected_file: Descriptor
    source_upload_path: str
    expires_at: str
    can_retry_upload: bool
    processing_version: str | None
    feature_schema_version: str | None
    model_bundle_version: str | None
    regression_target: Literal["peak_flexion_deg"] | None
    summary: Summary | None
    warnings: list[Warning]
    error: ErrorValue | None
    files: list[FileResource]

    @model_validator(mode="after")
    def ready_commit(self):
        if self.status == "ready":
            if self.summary is None or len(self.files) != 1 or self.error is not None or self.can_retry_upload:
                raise ValueError("Invalid ready publication")
            if any(value is None for value in [self.processing_version,self.feature_schema_version,self.model_bundle_version,self.regression_target]):
                raise ValueError("Ready results require pinned versions")
        elif self.summary is not None or self.files:
            raise ValueError("Partial results may not be public")
        return self


class InputFormat(StrictModel):
    id: Literal["raw_brace_csv_v1"]
    enabled: bool
    reason: str | None
    max_data_rows: int
    data_columns: Literal[44]


class Capabilities(StrictModel):
    api_version: Literal["15Nov2026_R5"]
    upload_transport: Literal["single_put"]
    supports_resumable_upload: Literal[False]
    input_formats: list[InputFormat]
    max_file_size_bytes: int
    max_result_size_bytes: int
    max_analysis_segments: int
    upload_expiry_seconds: int
    upload_idle_timeout_seconds: Number
    upload_request_timeout_seconds: Number
    max_open_sessions: int
    max_active_uploads: int
    max_waiting_jobs: int
    reservation_policy: Literal["nine_pending_excludes_running"]
    max_running_jobs: Literal[1]
    max_queue_wait_seconds: Number
    max_job_seconds: Number
    supported_tasks: list[Literal["exercise_classification","healthy_knee_flexion"]]
    classifier_labels: list[Label]
    supports_uncertainty_abstention: Literal[True]
    regression_target: Literal["peak_flexion_deg"]
    feature_schema_version: Literal["textile_features_v1"]
    processing_version: str | None
    model_bundle_version: str | None
    analysis_ready: bool
    service_ready: bool
    unavailable_reasons: list[str]



class ErrorResponse(StrictModel):
    error: ErrorValue
