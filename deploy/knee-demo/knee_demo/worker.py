"""Fresh bounded child: parse -> features -> parent acknowledgement -> predict."""
import argparse
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

from .bundle import admit_release
from .common import AppError, read_json, sha256_file, write_json
from .exports import result_csv, session_warnings, summarize, validate_segments
from .forest import predict_batch
from .raw import extract_features, validate_and_segment


def run(request_path):
    request = read_json(request_path, 262_144)
    work = Path(request["work"])
    watchdog = threading.Timer(request["job_seconds"], lambda: os._exit(70))
    watchdog.daemon = True
    watchdog.start()
    try:
        settings = SimpleNamespace(**request["limits"])
        source = Path(request["source"])
        if source.stat().st_size != request["expected_size_bytes"] or sha256_file(source) != request["expected_sha256"]:
            raise AppError("FILE_INTEGRITY_MISMATCH", "The received bytes do not match the registered file.", 422)
        bundle = admit_release(Path(request["release_dir"]), settings, smoke=False)
        if bundle["bundle_id"] != request["model_bundle_version"]:
            raise AppError("MODEL_UNAVAILABLE", "The pinned model release changed. Submit a new session after recovery.", 500)
        recording = validate_and_segment(source, bundle["preprocessing"], settings)
        batch = extract_features(recording, bundle["preprocessing"])
        write_json(work / "feature-ready.json", {"rows": len(batch.items)})
        deadline = time.monotonic() + request["job_seconds"]
        while not (work / "proceed").exists():
            if time.monotonic() >= deadline:
                raise AppError("PROCESSING_TIMEOUT", "Feature publication acknowledgement timed out.", 500)
            time.sleep(0.02)
        predictions = validate_segments(predict_batch(batch, bundle), settings.max_segments)
        applicability = bundle["provenance"]["applicability"]
        summary = summarize(predictions, applicability, batch.discarded_sample_count, batch.excluded_interval_count)
        warnings = session_warnings(predictions, summary, batch.warnings)
        metadata = {"model_bundle_version": bundle["bundle_id"], "processing_version": bundle["preprocessing"]["version"],
                    "target_provenance": bundle["regressor"]["target_provenance"], "applicability": applicability}
        exported = result_csv(request["session"], predictions, summary, warnings, metadata)
        if len(exported) > settings.max_result_bytes:
            raise AppError("RESULT_TOO_LARGE", "The complete result exceeds the export size limit.", 500)
        from .common import write_atomic
        write_atomic(work / "candidate.csv", exported)
        write_json(work / "outcome.json", {"rows": predictions, "summary": summary, "warnings": warnings, "metadata": metadata})
    except AppError as error:
        write_json(work / "outcome.json", {"error": error.record(request["request_id"])})
    except Exception:
        write_json(work / "outcome.json", {"error": AppError("MODEL_RUNTIME_ERROR", "The approved analysis could not complete safely.", 500).record(request["request_id"])})
    finally:
        watchdog.cancel()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", required=True)
    run(parser.parse_args().request)

