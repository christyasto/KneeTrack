"""One supervised subprocess; only this parent can publish ready results."""
import hashlib
import json
import logging
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from .common import AppError, canonical, new_id, private_path, read_json, sha256_file, utc_now, write_atomic, write_json
from .exports import result_csv, summarize, validate_segments
from .schemas import Warning

LOG = logging.getLogger("knee.jobs")
REJECTIONS = {"FILE_INTEGRITY_MISMATCH", "CSV_INVALID", "CSV_HEADER_INVALID", "CSV_LIMIT_EXCEEDED",
              "FILE_TOO_LARGE", "RECORDING_QUALITY_INVALID"}


class Supervisor:
    def __init__(self, repository, settings, generation, bundle):
        self.repo, self.settings = repository, settings
        self.generation, self.bundle = generation, bundle
        self.stop_event = threading.Event()
        self.child = None
        self.thread = threading.Thread(target=self.loop, name="knee-job-supervisor", daemon=True)

    def start(self):
        self.thread.start()

    def close(self):
        self.stop_event.set()
        self.thread.join(timeout=self.settings.job_seconds + 5)
        if self.thread.is_alive():
            raise RuntimeError("Worker supervisor did not stop")

    def loop(self):
        while not self.stop_event.is_set():
            row = None
            try:
                self.repo.expire()
                row = self.repo.next_job(self.generation)
                if row:
                    self.run_one(row)
                    continue
                self.clean_incomplete()
            except Exception:
                if row:
                    try:
                        self.repo.fail_job(row, AppError("STORAGE_ERROR", "The job could not be stored or started safely.", 500).record())
                    except Exception:
                        pass
                LOG.error(canonical({"event": "supervisor_error", "code": "STORAGE_ERROR"}))
            self.stop_event.wait(0.2)

    def clean_incomplete(self):
        for path in (self.settings.data_dir / "staging").glob("*.part"):
            pieces = path.name.split(".")
            if len(pieces) != 3:
                continue
            row = self.repo.one("SELECT status,attempt,expires,source_complete FROM sessions WHERE id=?", (pieces[0],))
            if row and row["status"] == "uploading" and row["attempt"] == pieces[1]:
                continue
            if row and row["source_complete"]:
                continue
            if row is None or time.time() >= row["expires"] or row["status"] in ("upload_failed", "failed", "expired", "rejected"):
                path.unlink(missing_ok=True)

    def terminate(self, process):
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=2)

    def run_one(self, row):
        settings = self.settings
        work = private_path(settings.data_dir / "work", row["job_token"])
        work.mkdir()
        descriptor = json.loads(row["descriptor"])
        versions = json.loads(row["versions"])
        request = {
            "source": str(private_path(settings.data_dir / "sources", row["source_name"])),
            "work": str(work), "release_dir": str(settings.release_dir),
            "model_bundle_version": versions["model_bundle_version"],
            "expected_size_bytes": descriptor["size_bytes"], "expected_sha256": descriptor["sha256"],
            "job_seconds": settings.job_seconds, "request_id": new_id(),
            "session": {"id": row["id"], "created_at": row["created_at"], "recorded_at": row["recorded_at"]},
            "limits": {key: getattr(settings, key) for key in ["max_file_bytes", "max_result_bytes", "max_raw_rows",
                                                               "max_segments", "max_field_bytes", "max_record_bytes", "allow_test_release"]},
        }
        write_json(work / "request.json", request)
        started = time.monotonic()
        deadline = row["run_at"] + settings.job_seconds
        process = None
        try:
            env = dict(os.environ)
            env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                       PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
            process = subprocess.Popen([sys.executable, "-m", "knee_demo.worker", "--request", str(work / "request.json")],
                                       cwd=str(Path(__file__).resolve().parent.parent), env=env,
                                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                       shell=False)
            self.child = process
            acknowledged = False
            while process.poll() is None:
                if self.stop_event.is_set():
                    raise AppError("PROCESSING_INTERRUPTED", "Server work stopped. Submit a new session after recovery.", 500)
                if time.time() >= deadline:
                    raise AppError("PROCESSING_TIMEOUT", "Analysis exceeded its running-job deadline.", 500)
                if not acknowledged and (work / "feature-ready.json").exists():
                    marker = read_json(work / "feature-ready.json", 1024)
                    if set(marker) != {"rows"} or type(marker["rows"]) is not int or not 0 <= marker["rows"] <= settings.max_segments:
                        raise ValueError("Invalid feature-ready message")
                    if not self.repo.mark_processing(row):
                        raise AppError("PROCESSING_INTERRUPTED", "The job's feature transition was fenced.", 500)
                    write_atomic(work / "proceed", b"1")
                    acknowledged = True
                self.stop_event.wait(0.02)
            if time.time() >= deadline:
                raise AppError("PROCESSING_TIMEOUT", "Analysis exceeded its running-job deadline.", 500)
            if process.returncode != 0 or not (work / "outcome.json").exists():
                raise AppError("MODEL_RUNTIME_ERROR", "The analysis process stopped before producing a complete result.", 500)
            result = read_json(work / "outcome.json")
            if "error" in result:
                error = result["error"]
                if set(error) != {"code", "message", "request_id", "retryable", "details"}:
                    raise ValueError("Invalid worker error")
                self.repo.fail_job(row, error, rejected=error["code"] in REJECTIONS and not acknowledged)
                return
            if not acknowledged or set(result) != {"rows", "summary", "warnings", "metadata"}:
                raise ValueError("Invalid worker outcome")
            rows = validate_segments(result["rows"], settings.max_segments)
            summary = result["summary"]
            warnings = [Warning.model_validate(value).model_dump() for value in result["warnings"]]
            metadata = result["metadata"]
            expected_metadata = {
                "model_bundle_version": versions["model_bundle_version"], "processing_version": versions["processing_version"],
                "target_provenance": self.bundle["regressor"]["target_provenance"],
                "applicability": self.bundle["provenance"]["applicability"]}
            if metadata != expected_metadata:
                raise ValueError("Pinned result metadata mismatch")
            if (type(summary["discarded_sample_count"]) is not int or summary["discarded_sample_count"] < 0 or
                    type(summary["excluded_interval_count"]) is not int or summary["excluded_interval_count"] < 0):
                raise ValueError("Invalid quality counts")
            expected_summary = summarize(rows, metadata["applicability"], summary["discarded_sample_count"], summary["excluded_interval_count"])
            if canonical(expected_summary) != canonical(summary):
                raise ValueError("Aggregate mismatch")
            csv_bytes = result_csv(request["session"], rows, summary, warnings, metadata)
            if len(csv_bytes) > settings.max_result_bytes or sha256_file(work / "candidate.csv") != hashlib.sha256(csv_bytes).hexdigest():
                raise ValueError("Candidate export mismatch/overrun")
            if self.stop_event.is_set() or time.time() >= deadline:
                raise AppError("PROCESSING_TIMEOUT", "Publication exceeded the running-job deadline.", 500)
            file_id = new_id()
            destination = private_path(settings.data_dir / "results", file_id + ".csv")
            write_atomic(destination, csv_bytes)
            record = {"id": file_id, "path": destination.name, "size_bytes": len(csv_bytes),
                      "sha256": hashlib.sha256(csv_bytes).hexdigest(), "created_at": utc_now()}
            self.repo.publish(row, rows, summary, warnings, record)
            LOG.info(canonical({"event": "job_ready", "session_id": row["id"], "segment_count": len(rows),
                                "duration_ms": round((time.monotonic() - started) * 1000),
                                "queue_ms": round((row["run_at"] - row["queued_at"]) * 1000),
                                "model_bundle_version": versions["model_bundle_version"]}))
        except AppError as error:
            self.repo.fail_job(row, error.record())
        except Exception:
            self.repo.fail_job(row, AppError("INTERNAL_ERROR", "Analysis results could not be published safely.", 500).record())
        finally:
            if process is not None:
                self.terminate(process)
            self.child = None

