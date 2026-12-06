"""Make SIMULATED drift copies of raw brace recordings, for demonstrating ops/drift_check.py.

Only the six knee resistance columns (Lateral/Central/Medial, left and right) change. The
device preamble, header, timestamps, quaternions and thigh data are copied unchanged, so
the output is still a valid Static4ML upload.

The app rescales each recording to its own first second of rest (z = 100 * (R / R0 - 1)),
so a brace that is simply "more resistive overall" is invisible to the model. The scenarios
therefore change what the model can actually see:

  sensor-drift  Resistance creeps upward during the recording (the known issue in our data:
                fabric sensors warm up and stretch). R' = R * (1 + rate * minutes since start).
  sensitivity   A different brace/sensor batch reacts more (or less) strongly to the same
                bend: R' = R0 + gain * (R - R0), with R0 = first-second median.
  noise         Extra sensor noise: R' = R * (1 + N(0, fraction)), seeded.

Usage (from deploy/knee-demo):
    python ops/make_drift_csv.py IN.csv OUT.csv --scenario sensor-drift --strength 10
    python ops/make_drift_csv.py IN_DIR OUT_DIR --scenario sensitivity --strength 1.5

Every output is labelled SIMULATED in the report; never present it as real patient data.
"""
import argparse
import csv
import io
from pathlib import Path

import numpy as np

RAW_HEADER_FIRST = "LEFT"
SIDES = {"L": {"time": 2, "sensors": [3, 4, 5]}, "R": {"time": 12, "sensors": [13, 14, 15]}}
DEFAULTS = {"sensor-drift": 10.0, "sensitivity": 1.5, "noise": 0.02}
HEADER_RECORD = 7  # device preamble (5) + blank (1) + header (1)


def number_text(value):
    return repr(float(value))


def transform(data, scenario, strength, seed=0):
    """Return new CSV bytes. `strength`: %/minute (sensor-drift), gain (sensitivity), sd fraction (noise)."""
    bom = data.startswith(b"\xef\xbb\xbf")
    text = data.decode("utf-8-sig")
    newline = "\r\n" if "\r\n" in text else "\n"
    rows = list(csv.reader(io.StringIO(text, newline=""), strict=True))
    final_newline = text.endswith(newline)
    rng = np.random.default_rng(seed)
    body = rows[HEADER_RECORD:]
    if len(rows) < HEADER_RECORD or rows[HEADER_RECORD - 1][:1] != [RAW_HEADER_FIRST]:
        raise ValueError("Not a Static4ML raw recording (header not found on record 7)")
    for spec in SIDES.values():
        present = [i for i, row in enumerate(body)
                   if len(row) > max(spec["sensors"]) and all(row[c] for c in [spec["time"], *spec["sensors"]])]
        if not present:
            continue
        stamps = np.array([float(body[i][spec["time"]]) for i in present]) / 1000
        minutes = (stamps - stamps[0]) / 60
        values = np.array([[float(body[i][c]) for c in spec["sensors"]] for i in present])
        if scenario == "sensor-drift":
            changed = values * (1 + strength / 100 * minutes)[:, None]
        elif scenario == "sensitivity":
            rest = values[(stamps - stamps[0]) <= 1.0]
            baseline = np.median(rest if len(rest) else values[:1], axis=0)
            changed = baseline + strength * (values - baseline)
        elif scenario == "noise":
            changed = values * (1 + rng.normal(0, strength, values.shape))
        else:
            raise ValueError(f"Unknown scenario {scenario}")
        changed = np.maximum(changed, 1e-6)  # the app rejects non-positive resistance
        for row_index, new in zip(present, changed):
            for column, value in zip(spec["sensors"], new):
                body[row_index][column] = number_text(value)
    output = io.StringIO(newline="")
    csv.writer(output, lineterminator=newline).writerows(rows[:HEADER_RECORD] + body)
    result = output.getvalue()
    if not final_newline:
        result = result[:-len(newline)]
    return (("﻿" if bom else "") + result).encode("utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("source", help="Raw CSV file or folder of CSVs")
    parser.add_argument("target", help="Output CSV file, or folder when the source is a folder")
    parser.add_argument("--scenario", choices=sorted(DEFAULTS), required=True)
    parser.add_argument("--strength", type=float, help="sensor-drift: %% per minute (default 10); "
                        "sensitivity: gain (default 1.5); noise: sd fraction (default 0.02)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    strength = DEFAULTS[args.scenario] if args.strength is None else args.strength
    source, target = Path(args.source), Path(args.target)
    pairs = ([(path, target / f"{path.stem}_SIMULATED_{args.scenario}.csv") for path in sorted(source.glob("*.csv"))]
             if source.is_dir() else [(source, target)])
    if source.is_dir():
        target.mkdir(parents=True, exist_ok=True)
    for index, (path_in, path_out) in enumerate(pairs):
        path_out.write_bytes(transform(path_in.read_bytes(), args.scenario, strength, args.seed + index))
    print(f"Wrote {len(pairs)} SIMULATED file(s) ({args.scenario}, strength {strength}) to {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
