"""Strict Static4ML parsing and a shared experimental textile-cycle adapter.

No filename, task-order label, reference angle, or subject identity enters features.
The algorithm is implemented here; scientific release approval is a separate gate.
"""
import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from .common import AppError, warning
from .schemas import FEATURES, Preprocessing

RAW_HEADER = (
    "LEFT", "Left Phone Timestamp", "Left Arduino Timestamp", "Lateral", "Central", "Medial",
    "Quat_W", "Quat_I", "Quat_J", "Quat_K",
    "RIGHT", "Right Phone Timestamp", "Right Arduino Timestamp", "Lateral", "Central", "Medial",
    "Quat_W", "Quat_I", "Quat_J", "Quat_K", "Left Elapsed (s)", "Right Elapsed (s)",
    "LEFT THIGH", "Left Thigh Phone Timestamp", "Left Thigh Arduino Timestamp",
    "Left Thigh Quat_W", "Left Thigh Quat_I", "Left Thigh Quat_J", "Left Thigh Quat_K",
    "Left Thigh Accel_X (m/s2)", "Left Thigh Accel_Y (m/s2)", "Left Thigh Accel_Z (m/s2)",
    "RIGHT THIGH", "Right Thigh Phone Timestamp", "Right Thigh Arduino Timestamp",
    "Right Thigh Quat_W", "Right Thigh Quat_I", "Right Thigh Quat_J", "Right Thigh Quat_K",
    "Right Thigh Accel_X (m/s2)", "Right Thigh Accel_Y (m/s2)", "Right Thigh Accel_Z (m/s2)",
    "Left Thigh Elapsed (s)", "Right Thigh Elapsed (s)",
)
MARKERS = {0: "LEFT", 10: "RIGHT", 22: "LEFT THIGH", 32: "RIGHT THIGH"}
PHONE_COLUMNS = {1, 11, 23, 33}
NUMERIC_COLUMNS = sorted(set(range(44)) - set(MARKERS) - PHONE_COLUMNS)


@dataclass
class RawRecording:
    streams: dict
    row_count: int


@dataclass
class Recording:
    streams: dict
    segments: list
    warnings: list
    discarded_sample_count: int
    excluded_interval_count: int


@dataclass
class FeatureBatch:
    items: list
    values: np.ndarray
    warnings: list
    discarded_sample_count: int
    excluded_interval_count: int


class BoundedLines:
    def __init__(self, handle, settings):
        self.handle, self.settings = handle, settings
        self.record_bytes, self.first = 0, True
        self.quote_state = "start"

    def __iter__(self):
        return self

    def __next__(self):
        raw = self.handle.readline(self.settings.max_record_bytes + 1)
        if not raw:
            raise StopIteration
        self.record_bytes += len(raw)
        if self.record_bytes > self.settings.max_record_bytes:
            raise AppError("CSV_LIMIT_EXCEEDED", "A CSV record exceeds the byte limit.")
        try:
            text = raw.decode("utf-8-sig" if self.first else "utf-8")
        except UnicodeDecodeError:
            raise AppError("CSV_INVALID", "The recording must use UTF-8 encoding.")
        self.first = False
        if "\x00" in text:
            raise AppError("CSV_INVALID", "Binary input is not a CSV recording.")
        # csv.reader(strict=True) allows quotes inside an unquoted field.
        # Reject that ambiguous form explicitly, including in metadata.
        for char in text:
            state = self.quote_state
            if state == "quoted":
                if char == '"':
                    self.quote_state = "after_quote"
            elif state == "after_quote":
                if char == '"':
                    self.quote_state = "quoted"
                elif char == ",":
                    self.quote_state = "start"
                elif char in "\r\n":
                    self.quote_state = "start"
                elif char not in "\r\n":
                    raise AppError("CSV_INVALID", "Malformed CSV quoting.")
            elif char == '"':
                if state != "start":
                    raise AppError("CSV_INVALID", "Malformed CSV quoting.")
                self.quote_state = "quoted"
            elif char == ",":
                self.quote_state = "start"
            elif char in "\r\n":
                self.quote_state = "start"
            else:
                self.quote_state = "unquoted"
        return text


def parse_raw(path, settings):
    """Validate every record before returning any samples for preprocessing."""
    if Path(path).stat().st_size > settings.max_file_bytes:
        raise AppError("FILE_TOO_LARGE", "The recording exceeds the file limit.")
    streams = {side: [] for side in ["L", "R"]}
    record = 0
    csv.field_size_limit(settings.max_field_bytes)
    with open(path, "rb") as handle:
        lines = BoundedLines(handle, settings)
        reader = csv.reader(lines, strict=True)
        try:
            for record, row in enumerate(reader, start=1):
                lines.record_bytes = 0
                if any(len(cell.encode("utf-8")) > settings.max_field_bytes for cell in row):
                    raise AppError("CSV_LIMIT_EXCEEDED", "A CSV field exceeds the byte limit.", details={"record": record})
                if record <= 5:
                    prefixes = ["Device Information", "LEFT Knee Device", "LEFT Device Address",
                                "RIGHT Knee Device", "RIGHT Device Address"]
                    if not 2 <= len(row) <= 44 or row[0] != prefixes[record - 1]:
                        raise AppError("CSV_INVALID", "The device preamble is invalid.", details={"record": record})
                    continue
                if record == 6:
                    if row:
                        raise AppError("CSV_INVALID", "Expected a blank record after the device preamble.")
                    continue
                if record == 7:
                    if tuple(row) != RAW_HEADER:
                        raise AppError("CSV_HEADER_INVALID", "Use the original ordered 44-column Static4ML header.")
                    continue
                if record - 7 > settings.max_raw_rows:
                    raise AppError("CSV_LIMIT_EXCEEDED", "Too many raw data records.", details={"limit": settings.max_raw_rows})
                if len(row) != 44:
                    raise AppError("CSV_INVALID", "A data record does not have 44 fields.", details={"record": record})
                for index, marker in MARKERS.items():
                    if row[index] and row[index] != marker:
                        raise AppError("CSV_INVALID", "Invalid device marker.", details={"record": record, "column": RAW_HEADER[index]})
                for index in PHONE_COLUMNS:
                    if row[index]:
                        try:
                            stamp = datetime.fromisoformat(row[index].replace("Z", "+00:00"))
                            if "T" not in row[index] or stamp.tzinfo is None:
                                raise ValueError()
                        except (ValueError, OverflowError):
                            raise AppError("CSV_INVALID", "Invalid phone timestamp.", details={"record": record, "column": RAW_HEADER[index]})
                numbers = {}
                for index in NUMERIC_COLUMNS:
                    if row[index]:
                        try:
                            value = float(row[index])
                            if not np.isfinite(value):
                                raise ValueError()
                        except ValueError:
                            raise AppError("CSV_INVALID", "A populated numeric field is not finite.", details={"record": record, "column": RAW_HEADER[index]})
                        numbers[index] = value
                for side, start, elapsed in [("L", 0, 20), ("R", 10, 21)]:
                    core = [start + i for i in [2, 3, 4, 5]]
                    populated = [i in numbers for i in core]
                    block_present = any(row[start:start + 10]) or bool(row[elapsed])
                    if block_present and (not all(populated) or row[start] != MARKERS[start]):
                        raise AppError("CSV_INVALID", "A knee timestamp/resistance block is incomplete.",
                                       details={"record": record, "side": side})
                    if all(populated):
                        if numbers[start + 2] < 0:
                            raise AppError("CSV_INVALID", "Arduino timestamps must be nonnegative.", details={"record": record, "side": side})
                        streams[side].append((numbers[start + 2] / 1000,
                                              [numbers[start + i] for i in [3, 4, 5]], record - 8))
        except csv.Error:
            raise AppError("CSV_INVALID", "Malformed CSV record or field size.", details={"record": max(record, 0)})
    if record < 8:
        raise AppError("CSV_INVALID", "The recording has no data records.")
    return RawRecording(streams, record - 7)


def quality_error(message, side, column=None):
    details = {"side": side}
    if column:
        details["column"] = column
    return AppError("RECORDING_QUALITY_INVALID", message, details=details)


def prepare_stream(samples, side, config):
    if not samples:
        raise quality_error("Required knee signals are absent.", side, "lateral/central/medial")
    first_row, last_row = samples[0][2], samples[-1][2]
    # Missing denominator is the active knee block interval, not thigh-only tails.
    missing = 1 - len(samples) / (last_row - first_row + 1)
    if missing > config.max_missing_fraction:
        raise quality_error("Required knee signals have too many interior missing samples.", side)
    kept, discarded, last = [], 0, None
    for sample in samples:
        stamp = sample[0]
        if last is not None and last - stamp > config.reset_backtrack_s:
            raise quality_error("An unexplained Arduino clock reset was detected.", side, "arduino_ms")
        if last is not None and stamp <= last:
            discarded += 1
            continue
        kept.append(sample)
        last = stamp
    if discarded / len(samples) > config.max_discarded_fraction or len(kept) < config.min_samples:
        raise quality_error("Too few usable knee samples remain after clock cleanup.", side)
    time = np.array([s[0] for s in kept], dtype=np.float64)
    time -= time[0]
    resistance = np.array([s[1] for s in kept], dtype=np.float64)
    gaps = np.diff(time)
    rate = 1 / np.median(gaps)
    if time[-1] < config.min_duration_s or not config.min_rate_hz <= rate <= config.max_rate_hz:
        raise quality_error("Knee duration or measured sampling rate is outside the approved profile.", side)
    if np.max(gaps) > config.max_gap_s:
        raise quality_error("A knee-clock gap exceeds the approved bound; no gap was filled.", side)
    if np.any(resistance <= 0):
        column = ["lateral", "central", "medial"][int(np.where(resistance <= 0)[1][0])]
        raise quality_error("Required resistance readings must be positive.", side, column)
    calibration = resistance[time <= config.calibration_window_s]
    if len(calibration) < config.min_segment_samples or time[-1] < config.calibration_window_s:
        raise quality_error("The declared initial-rest calibration window is unavailable.", side)
    r0 = np.median(calibration, axis=0)
    cv = np.std(calibration, axis=0) / np.mean(calibration, axis=0)
    if np.any(cv > config.calibration_max_cv):
        raise quality_error("Initial-rest calibration is unstable under the approved profile.", side)
    normalized = 100 * (resistance / r0 - 1)
    return {"time": time, "z": normalized, "r0": r0}, discarded


def cycle_intervals(time, values, config):
    """Valley/peak/valley candidates, without exercise or fixed-order routing."""
    width = config.smoothing_samples
    padded = np.pad(values, (width // 2, width // 2), mode="edge")
    smooth = np.convolve(padded, np.ones(width) / width, mode="valid")
    direction = np.sign(np.diff(smooth))
    moving = np.flatnonzero(direction)
    if not len(moving):
        return []
    valleys = [int(moving[0])] if direction[moving[0]] > 0 else []
    for previous, following in zip(moving, moving[1:]):
        if direction[previous] < 0 and direction[following] > 0:
            valleys.append(int(previous + 1))
    if direction[moving[-1]] < 0:
        valleys.append(int(moving[-1] + 1))
    intervals = []
    for left, right in zip(valleys, valleys[1:]):
        duration = time[right] - time[left]
        peak = left + int(np.argmax(smooth[left:right + 1]))
        prominence = min(smooth[peak] - smooth[left], smooth[peak] - smooth[right])
        if config.min_rep_duration_s <= duration <= config.max_rep_duration_s and prominence >= config.prominence_percent:
            intervals.append((left, right, "repetition_candidate"))
    return intervals


def activity_intervals(time, values, config):
    """textile_activity_v1: bursts of signal change on any channel, separated by still periods.

    Each channel is smoothed with the same moving average as textile_cycles_v1; the activity is the sum over
    the three channels of |d smoothed / dt| (percent of R0 per second). Samples above the threshold are active;
    active runs closer than activity_merge_gap_s are joined (a short pause at the turn of a rep stays inside
    it); joined runs whose duration is inside the repetition bounds become candidates. It assumes a short
    still pause between repetitions, as the exercise protocol asks."""
    width = config.smoothing_samples
    padded = np.pad(values, ((width // 2, width // 2), (0, 0)), mode="edge")
    kernel = np.ones(width) / width
    smooth = np.column_stack([np.convolve(padded[:, j], kernel, mode="valid") for j in range(values.shape[1])])
    rate = np.abs(np.diff(smooth, axis=0)) / np.diff(time)[:, None]
    active = np.concatenate([[False], rate.sum(axis=1) > config.activity_threshold_pct_per_s])
    edges = np.flatnonzero(np.diff(np.concatenate([[0], active.astype(int), [0]])))
    runs = []
    for left, right in zip(edges[::2], edges[1::2] - 1):
        left = max(int(left) - 1, 0)                  # include the sample where the rise starts
        if runs and time[left] - time[runs[-1][1]] <= config.activity_merge_gap_s:
            runs[-1][1] = int(right)
        else:
            runs.append([left, int(right)])
    return [(left, right, "repetition_candidate") for left, right in runs
            if config.min_rep_duration_s <= time[right] - time[left] <= config.max_rep_duration_s]


def validate_and_segment(raw_path, preprocessing_config, settings):
    config = Preprocessing.model_validate(preprocessing_config)
    raw = parse_raw(raw_path, settings)
    streams, segments, warnings = {}, [], []
    discarded_total, excluded = 0, 0
    for side in sorted(config.required_sides):
        stream, discarded = prepare_stream(raw.streams[side], side, config)
        streams[side] = stream
        discarded_total += discarded
        if discarded:
            warnings.append(warning("SAMPLES_DISCARDED", "Repeated/backward knee-clock samples were discarded.",
                                    side=side, count=discarded))
        time = stream["time"]
        if config.version == "textile_activity_v1":
            candidates = activity_intervals(time, stream["z"], config)
        else:
            candidates = cycle_intervals(time, stream["z"][:, 1], config)
        gaps, last = [], 0
        for left, right, _ in candidates:
            if left > last:
                gaps.append((last, left))
            last = right
        if last < len(time) - 1:
            gaps.append((last, len(time) - 1))
        intervals = list(candidates)
        for left, right in gaps:
            start = left
            while start < right:
                end = int(np.searchsorted(time, time[start] + config.background_window_s, side="left"))
                if end > right or time[right] - time[start] < config.background_window_s:
                    excluded += 1
                    break
                intervals.append((start, end, "background_window"))
                start = end
        for left, right, kind in sorted(intervals):
            if right - left + 1 < config.min_segment_samples:
                excluded += 1
                continue
            # Segment-level gate uses actual clocks. No interpolation or zero fill.
            local_time = time[left:right + 1]
            rate = 1 / np.median(np.diff(local_time))
            if np.max(np.diff(local_time)) > config.max_gap_s or not config.min_rate_hz <= rate <= config.max_rate_hz:
                excluded += 1
                continue
            ordinal = len(segments) + 1
            if ordinal > settings.max_segments:
                raise AppError("CSV_LIMIT_EXCEEDED", "Too many analysis segments.", details={"limit": settings.max_segments})
            segments.append({"segment_id": f"S{ordinal:05d}", "ordinal": ordinal, "side": side,
                             "segment_kind": kind, "start_s": float(time[left]), "end_s": float(time[right]),
                             "duration_s": float(time[right] - time[left]), "slice": (left, right)})
    if excluded:
        warnings.append(warning("INTERVALS_EXCLUDED", "Intervals did not meet the frozen segment/window policy.",
                                count=excluded))
    if not segments and not config.allow_zero_segments:
        raise AppError("RECORDING_QUALITY_INVALID", "No sufficient usable analysis interval remains under the approved profile.")
    return Recording(streams, segments, warnings, discarded_total, excluded)


def correlation(a, b):
    a, b = a - np.mean(a), b - np.mean(b)
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return 0.0 if norm <= 1e-12 else float(np.dot(a, b) / norm)


def extract_features(recording, preprocessing_config):
    """Population std; linear percentiles; real clock slopes; nine decimals."""
    Preprocessing.model_validate(preprocessing_config)
    rows, identities = [], []
    for segment in recording.segments:
        stream = recording.streams[segment["side"]]
        left, right = segment["slice"]
        time = stream["time"][left:right + 1]
        z = stream["z"][left:right + 1]
        values = []
        for column in range(3):
            x = z[:, column]
            values.extend([np.std(x, ddof=0), np.percentile(x, 10, method="linear"),
                           np.percentile(x, 90, method="linear"), np.max(x) - np.min(x),
                           np.mean(np.abs(np.diff(x) / np.diff(time))),
                           np.mean(x[-5:]) - np.mean(x[:5])])
        values.extend([correlation(z[:, 0], z[:, 1]), correlation(z[:, 0], z[:, 2]),
                       correlation(z[:, 1], z[:, 2]), time[-1] - time[0]])
        rows.append(np.round(values, 9))
        identities.append({key: value for key, value in segment.items() if key != "slice"})
    matrix = np.array(rows, dtype=np.float64).reshape((-1, 22))
    if not np.isfinite(matrix).all():
        raise AppError("FEATURE_INVALID", "Feature extraction produced invalid values.", status=500)
    if len({(s["segment_id"], s["side"]) for s in identities}) != len(identities):
        raise AppError("FEATURE_INVALID", "Feature identities are not unique.", status=500)
    return FeatureBatch(identities, matrix, recording.warnings, recording.discarded_sample_count,
                        recording.excluded_interval_count)

