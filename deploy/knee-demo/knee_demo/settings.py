"""One settings source for admission, capabilities, CLI and tests."""
import os
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    release_dir: Path
    signing_secret: str
    origin: str = "https://localhost:8443"
    max_file_bytes: int = 20_971_520
    max_result_bytes: int = 20_971_520
    max_json_bytes: int = 65_536
    max_raw_rows: int = 100_000
    max_segments: int = 10_000
    max_field_bytes: int = 65_536
    max_record_bytes: int = 262_144
    upload_idle_seconds: float = 60
    upload_total_seconds: float = 600
    upload_expiry_seconds: int = 86_400
    queue_seconds: float = 600
    job_seconds: float = 60
    pending_slots: int = 9
    open_sessions: int = 3
    data_cap_bytes: int = 1_073_741_824
    disk_margin_bytes: int = 134_217_728
    auth_seconds: int = 28_800
    auth_idle_seconds: int = 3_600
    issuer: str = "knee-demo"
    audience: str = "knee-browser"
    allow_test_release: bool = False  # Constructor-only: never enabled by environment/CLI.
    drift_dir: Path | None = None  # Read-only folder of drift reports published by ops/drift_check.py
    live_model_path: Path | None = None  # Optional two-knee live forest (knee-rehab-ml scripts/run_live_both.py)

    def __post_init__(self):
        if len(self.signing_secret.encode()) < 32:
            raise ValueError("Supply a randomly generated signing secret of at least 32 bytes")
        parsed = urlsplit(self.origin)
        if parsed.scheme != "https" or not parsed.netloc or parsed.path or parsed.query or parsed.fragment:
            raise ValueError("KNEE_ORIGIN must be a single HTTPS origin without a trailing slash")
        if not 1 <= self.pending_slots <= 9 or not 1 <= self.open_sessions <= 3:
            raise ValueError("Unsupported concurrency settings")
        if self.data_dir.resolve() == self.release_dir.resolve():
            raise ValueError("Data and approved releases need separate directories")

    @classmethod
    def from_env(cls):
        secret_file = os.environ.get("KNEE_SECRET_FILE", "local/secrets/signing.key")
        secret = Path(secret_file).read_text(encoding="utf-8").strip()
        return cls(
            data_dir=Path(os.environ.get("KNEE_DATA_DIR", "local/data")).resolve(),
            release_dir=Path(os.environ.get("KNEE_RELEASE_DIR", "release")).resolve(),
            signing_secret=secret,
            origin=os.environ.get("KNEE_ORIGIN", "https://localhost:8443"),
            data_cap_bytes=int(os.environ.get("KNEE_DATA_CAP_BYTES", 1_073_741_824)),
            drift_dir=Path(os.environ.get("KNEE_DRIFT_DIR", "local/drift")).resolve(),
            live_model_path=Path(os.environ.get("KNEE_LIVE_MODEL", "local/live/live_both_model.npz")).resolve(),
        )

    def capabilities(self, bundle=None, reasons=None):
        reasons = list(reasons or [])
        ready = bundle is not None and not reasons
        return {
            "api_version": "15Nov2026_R5", "upload_transport": "single_put",
            "supports_resumable_upload": False,
            "input_formats": [{"id": "raw_brace_csv_v1", "enabled": ready,
                              "reason": None if ready else "An approved model and raw adapter release is required.",
                              "max_data_rows": self.max_raw_rows, "data_columns": 44}],
            "max_file_size_bytes": self.max_file_bytes, "max_result_size_bytes": self.max_result_bytes,
            "max_analysis_segments": self.max_segments, "upload_expiry_seconds": self.upload_expiry_seconds,
            "upload_idle_timeout_seconds": self.upload_idle_seconds,
            "upload_request_timeout_seconds": self.upload_total_seconds,
            "max_open_sessions": self.open_sessions, "max_active_uploads": self.pending_slots,
            "max_waiting_jobs": self.pending_slots,
            "reservation_policy": "nine_pending_excludes_running", "max_running_jobs": 1,
            "max_queue_wait_seconds": self.queue_seconds, "max_job_seconds": self.job_seconds,
            "supported_tasks": ["exercise_classification", "healthy_knee_flexion"] if ready else [],
            "classifier_labels": ["heel_slide", "seated_knee_extension", "sit_to_stand", "none_detected"],
            "supports_uncertainty_abstention": True, "regression_target": "peak_flexion_deg",
            "feature_schema_version": "textile_features_v1",
            "processing_version": bundle["preprocessing"]["version"] if ready else None,
            "model_bundle_version": bundle["bundle_id"] if ready else None,
            "analysis_ready": ready, "service_ready": ready, "unavailable_reasons": reasons,
        }

