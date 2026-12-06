"""Build the reference ranges the patient insights compare against.

Runs the approved release over recordings the model never trained on (the validation donor group), groups them
by scenario (healthy / moderate / severe, from the V23B / V23M / V23S file-name prefix) and writes, per exercise,
the typical time per repetition and the typical heel-slide bend as the app itself measures them.

Run inside the app image so the runtime matches serving, for example:
  docker run --rm --user 0 --network none -v "${PWD}/release:/release:ro" -v "<recordings>:/rec:ro" -v "${PWD}:/out" \
    -e KNEE_RELEASE_DIR=/release -e KNEE_DATA_DIR=/tmp/data -e KNEE_SECRET_FILE=/tmp/key --entrypoint sh knee-demo:local \
    -c "head -c 48 /dev/urandom | base64 > /tmp/key && python /out/ops/build_insight_reference.py /rec /out/knee_demo/insight_reference.json"
"""
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from knee_demo.bundle import admit_release
from knee_demo.forest import predict_batch
from knee_demo.raw import extract_features, validate_and_segment
from knee_demo.settings import Settings

SCENARIOS = {"B": "healthy", "M": "moderate", "S": "severe"}
EXERCISES = ["heel_slide", "seated_knee_extension", "sit_to_stand"]


def quartiles(values):
    values = sorted(values)
    if len(values) < 4:
        return None
    q = statistics.quantiles(values, n=4, method="inclusive")
    return {"p25": round(q[0], 2), "median": round(q[1], 2), "p75": round(q[2], 2), "n": len(values)}


def side_values(rows):
    """Per side: median seconds per rep for each exercise, and median heel-slide bend."""
    durations, bends = defaultdict(list), defaultdict(list)
    for row in rows:
        label = row["exercise"]["label"]
        if row["segment_kind"] != "repetition_candidate" or label not in EXERCISES:
            continue
        durations[(row["side"], label)].append(row["end_s"] - row["start_s"])
        if label == "heel_slide" and row["flexion"]["status"] == "predicted":
            bends[row["side"]].append(row["flexion"]["value_deg"])
    out = {}
    for side in "LR":
        out[side] = {e: statistics.median(durations[(side, e)]) if durations[(side, e)] else None for e in EXERCISES}
        out[side]["bend"] = statistics.median(bends[side]) if bends[side] else None
        out[side]["reps"] = {e: len(durations[(side, e)]) for e in EXERCISES}
    return out


def main(recordings, out):
    """Moderate and severe sessions affect one knee, so their reference is the affected (slower heel-slide) side;
    the healthy reference uses both sides of the healthy sessions."""
    settings = Settings.from_env()
    bundle = admit_release(settings.release_dir, settings, smoke=False)
    duration, bend, reps = defaultdict(list), defaultdict(list), defaultdict(list)
    files = sorted(Path(recordings).glob("V23[BMS]*.csv"))
    for path in files:
        scenario = SCENARIOS[path.name[3]]
        recording = validate_and_segment(path, bundle["preprocessing"], settings)
        values = side_values(predict_batch(extract_features(recording, bundle["preprocessing"]), bundle))
        if scenario == "healthy":
            sides = ["L", "R"]
        else:
            sides = [max("LR", key=lambda s: values[s]["heel_slide"] or 0)]
        for side in sides:
            for label in EXERCISES:
                if values[side][label] is not None:
                    duration[(scenario, label)].append(values[side][label])
                reps[(scenario, label)].append(values[side]["reps"][label])
            if values[side]["bend"] is not None:
                bend[scenario].append(values[side]["bend"])
        print(path.name, scenario, sides, values, flush=True)
    reference = {
        "schema": "insight_reference_v2",
        "model_bundle_version": bundle["bundle_id"],
        "source": "validation donor group (never used for training or testing), measured by the approved release; "
                  "values are per-side medians; moderate and severe use the affected side",
        "recordings": len(files),
        "rep_duration_s": {s: {e: quartiles(duration[(s, e)]) for e in EXERCISES} for s in SCENARIOS.values()},
        "heel_slide_peak_flexion_deg": {s: quartiles(bend[s]) for s in SCENARIOS.values()},
        "reps_per_side": {s: {e: quartiles(reps[(s, e)]) for e in EXERCISES} for s in SCENARIOS.values()},
    }
    Path(out).write_text(json.dumps(reference, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(reference, indent=2))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
