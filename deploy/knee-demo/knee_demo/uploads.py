"""Whole-file PUT. Source bytes are committed once; retries always start at zero."""
import asyncio
import json
import os
import time

from starlette.requests import ClientDisconnect

from .common import AppError, private_path, sync_directory


async def receive_source(request, repo, settings, user, identifier, generation, bundle):
    repo.session(identifier, user)  # Non-disclosing authorization before any state.
    row, attempt = repo.claim_upload(identifier, user, generation, bundle is not None)
    if attempt is None:
        return row, 200 if row["status"] == "ready" else 202
    partial = private_path(settings.data_dir / "staging", f"{identifier}.{attempt}.part")
    source = private_path(settings.data_dir / "sources", f"{identifier}.{attempt}.csv")
    expected = json.loads(row["descriptor"])["size_bytes"]
    received, complete, committed = 0, False, False
    started = time.monotonic()
    try:
        with partial.open("xb") as handle:
            iterator = request.stream().__aiter__()
            while True:
                remaining = min(settings.upload_total_seconds - (time.monotonic() - started),
                                row["expires"] - time.time())
                if remaining <= 0:
                    raise asyncio.TimeoutError()
                try:
                    chunk = await asyncio.wait_for(iterator.__anext__(), min(settings.upload_idle_seconds, remaining))
                except StopAsyncIteration:
                    complete = True
                    break
                received += len(chunk)
                if received > settings.max_file_bytes or received > expected:
                    raise AppError("FILE_TOO_LARGE" if received > settings.max_file_bytes else "FILE_SIZE_MISMATCH",
                                   "The request exceeds the registered file size. Create a new session for changed bytes.", 413,
                                   details={"expected_size_bytes": expected, "received_size_bytes": received})
                handle.write(chunk)
            if complete and received == expected:
                if not repo.mark_received_complete(identifier, attempt):
                    raise AppError("PROCESSING_INTERRUPTED", "The upload completion was fenced.", 500)
            handle.flush()
            os.fsync(handle.fileno())
        if row["expires"] <= time.time():
            raise AppError("SESSION_EXPIRED", "This unfinished session has expired. Create a new session.", 410)
        if received != expected or partial.stat().st_size != expected:
            raise AppError("UPLOAD_INCOMPLETE", "The complete file was not received. Check status before retrying the entire original file.",
                           409, True, {"expected_size_bytes": expected, "received_size_bytes": received})
        os.replace(partial, source)
        sync_directory(source.parent)
        committed = True
        versions = {"processing_version": bundle["preprocessing"]["version"], "feature_schema_version": "textile_features_v1",
                    "model_bundle_version": bundle["bundle_id"], "regression_target": "peak_flexion_deg"}
        if not repo.upload_end(identifier, attempt, "verifying", source_name=source.name, versions=versions):
            raise AppError("PROCESSING_INTERRUPTED", "Upload publication was fenced. Check the current status.", 500)
        return repo.session(identifier, user), 202
    except (asyncio.TimeoutError, ClientDisconnect, asyncio.CancelledError) as exception:
        expired = row["expires"] <= time.time()
        error = AppError("SESSION_EXPIRED" if expired else "UPLOAD_TIMEOUT" if isinstance(exception, asyncio.TimeoutError) else "UPLOAD_INCOMPLETE",
                         "Check session status before retrying the entire original file.",
                         410 if expired else 408 if isinstance(exception, asyncio.TimeoutError) else 409, not expired,
                         {"expected_size_bytes": expected, "received_size_bytes": received})
        try:
            if not committed and not (complete and received == expected):
                partial.unlink(missing_ok=True)
            repo.upload_end(identifier, attempt, "expired" if expired else "failed" if committed else "upload_failed",
                            error.record(request.state.request_id))
        except OSError:
            repo.upload_end(identifier, attempt, "failed", AppError("STORAGE_ERROR", "Incomplete staging could not be cleaned safely.", 500).record(request.state.request_id))
        if isinstance(exception, asyncio.CancelledError):
            raise
        raise error
    except AppError as error:
        state = "expired" if error.code == "SESSION_EXPIRED" else "upload_failed" if error.code == "UPLOAD_INCOMPLETE" else "rejected"
        if committed:
            state = "failed"
        try:
            if not committed and not (complete and received == expected):
                partial.unlink(missing_ok=True)
            repo.upload_end(identifier, attempt, state, error.record(request.state.request_id))
        except OSError:
            repo.upload_end(identifier, attempt, "failed", AppError("STORAGE_ERROR", "Staging cleanup failed.", 500).record(request.state.request_id))
        raise
    except (OSError, Exception) as error:
        # Retain full source/candidate data. No internal path or exception is returned.
        repo.upload_end(identifier, attempt, "failed", AppError("STORAGE_ERROR", "The upload could not be stored safely.", 500).record(request.state.request_id))
        raise AppError("STORAGE_ERROR", "The upload could not be stored safely. Check status and contact the operator.", 500)

