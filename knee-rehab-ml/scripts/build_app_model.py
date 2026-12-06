"""Build the model the web app deploys, from the simulated V2.3 cohort, through the app's own pipeline.

    python scripts/build_app_model.py                       # full build (run in the app's Docker image, see below)
    python scripts/build_app_model.py --quick               # small smoke build (a few sessions, few trees)

Why through the app's pipeline: the model study (run_synthetic_study.py) scores models on repetitions that
were cut in advance. The app instead receives a whole recording, finds the repetitions itself and computes
the 22 features on what it found. A model trained on the pre-cut table would be judged on different inputs
than it gets in use. So this script:

  1. stitches every simulated session into a full recording in the app's upload format
     (kneeml/app_recordings.py: rest, ramps and a walking-like bout are added between the simulated reps);
  2. tunes the app's rep finder (textile_activity_v1) on training sessions only;
  3. runs the app's own code (knee_demo.raw.validate_and_segment + extract_features) on every recording and
     labels each segment it finds from the known sample labels (exercise, or none_detected for rest /
     transition / walking);
  4. trains our own NumPy random forests (kneeml/scratch.py):
       classifier, 4 classes, on features z-scored within each upload (the app's
       within_upload_repetition_zscore_v1 step, the "session-normalised" winner of the model study);
       regressor, two outputs (lowest knee angle, range of motion), on healthy (baseline) sessions only;
     tuned on the validation sessions (donor P07), then tested once on the test sessions (donor P08);
  5. exports the two model files in the app's format, with parity fixtures and evidence (the release),
     and checks the files load and reproduce through the app's own admission code;
  6. evaluates the exported release end to end on the test recordings and writes the demo set.

Outputs:
  build/app_model/            (git-ignored) recordings, cached features, release/, demo/
  reports/app_model/          (committed) results tables and summary.json

The release must be built in the same Python/NumPy as the app image (the app refuses a model made in a
different runtime). From the repository root, with Docker running:

    docker build --target production -t knee-demo:local deploy/knee-demo
    docker run --rm --user 0 -v "${PWD}:/repo" -w /repo/knee-rehab-ml -e PYTHONPATH=/repo/deploy/knee-demo:/repo/knee-rehab-ml/src \
        --entrypoint python knee-demo:local scripts/build_app_model.py

(PowerShell or macOS/Linux shells; in Windows cmd use "%cd%" in place of "${PWD}".) Without Docker, any Python 3.11.18
environment with NumPy 2.4.4 (deploy/knee-demo/requirements.txt) gives the same runtime.

To rebuild the committed release in deploy/knee-demo/release/ byte for byte, add the build date and source commit it
records: --release-date 20261125 --source-commit d036ca6174973f2a469c84e284be5ceb581a0044
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parents[1]
REPO = PKG.parent
APP = REPO / "deploy" / "knee-demo"
for path in (PKG / "src", APP):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from kneeml import app_recordings as ar  # noqa: E402
from kneeml import scratch  # noqa: E402
from knee_demo import bundle as kb  # noqa: E402
from knee_demo import forest, raw  # noqa: E402
from knee_demo.common import digest_json, sha256_file  # noqa: E402
from knee_demo.schemas import CLASSES, FEATURES  # noqa: E402
from knee_demo.settings import Settings  # noqa: E402

RANDOM_STATE = 20261125
EXERCISES = CLASSES[:3]
NEGATIVE_TYPES = ["rest", "transition", "walking"]
SIGNALS = sorted(f"{side}.knee.{name}" for side in "LR" for name in ["arduino_ms", "lateral", "central", "medial"])
BASE_CONFIG = {
    "version": "textile_activity_v1", "protocol": "static4ml_initial_rest", "evidence_ref": "preprocessing_evidence",
    "required_sides": ["L", "R"], "required_signals_by_stage": {s: SIGNALS for s in
                                                               ["calibration", "segmentation", "features", "inference"]},
    "units": "ohm", "calibration_window_s": 1.0, "calibration_max_cv": 0.1, "min_samples": 1000,
    "min_duration_s": 10.0, "min_rate_hz": 80.0, "max_rate_hz": 120.0, "max_missing_fraction": 0.05,
    "max_discarded_fraction": 0.05, "max_gap_s": 0.25, "reset_backtrack_s": 1.0, "smoothing_samples": 25,
    "prominence_percent": 5.0, "min_rep_duration_s": 0.6, "max_rep_duration_s": 10.0, "background_window_s": 2.0,
    "min_segment_samples": 20, "allow_zero_segments": True,
    "classifier_normalisation": "within_upload_repetition_zscore_v1",
    "activity_threshold_pct_per_s": 15.0, "activity_merge_gap_s": 1.6,
    "regression_feature_ranges": [[-1e9, 1e9]] * 22,          # replaced by the healthy training ranges
}
DETECTOR_GRID = [(thr, gap) for thr in (15.0, 20.0, 30.0, 40.0) for gap in (0.6, 0.8, 1.0, 1.2)]
CLASSIFIER_GRID = [{"min_samples_leaf": leaf, "max_features": mf} for leaf in (8, 15) for mf in ("sqrt", 0.5)]
REGRESSOR_GRID = [{"min_samples_leaf": leaf, "max_features": mf} for leaf in (3, 10) for mf in (0.5, 1.0)]
POLICY_GRID = [(t, g) for t in (0.35, 0.45, 0.55) for g in (0.05, 0.10, 0.20)]
MIN_COVERAGE = 0.90                     # the abstention rule may set aside at most 10% of validation segments
MAX_DEPTH = 30                          # the app admits trees up to depth 32
NODE_BUDGET = 250_000                   # the app's limit on total nodes per forest


def log(*parts):
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


def settings_for(tmp):
    return Settings(data_dir=Path(tmp) / "data", release_dir=Path(tmp) / "release", signing_secret="b" * 40)


def session_seed(session_id):
    return int(hashlib.sha256(session_id.encode()).hexdigest()[:8], 16)


# ----------------------------------------------------------------------------- 1. recordings

def build_recordings(out, quick):
    root = out / "recordings"
    manifest = []
    for split in ["train", "validation", "test"]:
        folder = root / split
        folder.mkdir(parents=True, exist_ok=True)
        sessions = ar.training_sessions() if split == "train" else ar.heldout_sessions(split)
        for index, (info, reps) in enumerate(sessions):
            if quick and index % (30 if split == "train" else 10):
                continue
            csv_path = folder / f"{info['session_id']}.csv"
            side_path = folder / f"{info['session_id']}.labels.npz"
            if not (csv_path.exists() and side_path.exists()):
                streams = ar.stitch_session(reps, session_seed(info["session_id"]))
                ar.write_static4ml(csv_path, streams)
                np.savez_compressed(side_path, **{f"{s}_{k}": np.asarray(streams[s][k]) for s in "LR"
                                                  for k in ["label", "angle", "rep_id"]})
            manifest.append({**info, "path": str(csv_path.relative_to(out)).replace("\\", "/")})
        log(f"recordings {split}: {sum(m['split'] == split for m in manifest)}")
    return manifest


def sidecar(out, entry):
    with np.load(out / entry["path"].replace(".csv", ".labels.npz")) as z:
        return {s: {"label": z[f"{s}_label"].tolist(), "angle": z[f"{s}_angle"],
                    "rep_id": z[f"{s}_rep_id"].tolist()} for s in "LR"}


# ----------------------------------------------------------------------------- 2-3. app segmentation + labels

def _segment_one(job):
    out, entry, config, tmp = job
    batch = raw.extract_features(raw.validate_and_segment(out / entry["path"], config, settings_for(tmp)), config)
    streams = sidecar(out, entry)
    labels = ar.label_segments(batch.items, streams)
    rep_match = rep_matches(batch.items, streams)
    return entry, batch.items, batch.values, labels, rep_match


def rep_matches(items, streams, min_iou=0.5):
    """How many true reps have an app repetition candidate overlapping them by IoU >= 0.5."""
    found = total = 0
    for side in "LR":
        rid = np.array(streams[side]["rep_id"])
        spans = [(int(round(i["start_s"] * ar.HZ)), int(round(i["end_s"] * ar.HZ))) for i in items
                 if i["side"] == side and i["segment_kind"] == "repetition_candidate"]
        for rep in sorted(set(rid.tolist()) - {""}):
            where = np.flatnonzero(rid == rep)
            a, b = where[0], where[-1]
            total += 1
            found += any((min(b, d) - max(a, c)) / (max(b, d) - min(a, c)) >= min_iou for c, d in spans)
    return found, total


def segment_all(out, manifest, config, workers, tmp):
    jobs = [(out, entry, config, tmp) for entry in manifest]
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(_segment_one, jobs, chunksize=2))
    rows = []
    for entry, items, values, labels, match in results:
        for item, value, lab in zip(items, values, labels):
            rows.append({**entry, **item, **lab, "x": value})
    return rows, results


def tune_detector(out, manifest, workers, tmp):
    """Pick the rep finder's threshold and merge gap on training sessions only (every 10th session)."""
    subset = [m for m in manifest if m["split"] == "train"][::10]
    table = []
    for thr, gap in DETECTOR_GRID:
        config = {**BASE_CONFIG, "activity_threshold_pct_per_s": thr, "activity_merge_gap_s": gap}
        _, results = segment_all(out, subset, config, workers, tmp)
        found = sum(r[4][0] for r in results)
        total = sum(r[4][1] for r in results)
        candidates = sum(sum(i["segment_kind"] == "repetition_candidate" for i in r[1]) for r in results)
        table.append({"threshold_pct_per_s": thr, "merge_gap_s": gap, "reps_found": found, "reps_total": total,
                      "rep_recall": found / total, "candidates_per_true_rep": candidates / total})
        log(f"detector thr={thr} gap={gap}: reps found {found}/{total}, candidates per rep {candidates / total:.2f}")
    best = max(table, key=lambda r: (round(r["rep_recall"], 3), -r["candidates_per_true_rep"]))
    return best, table


# ----------------------------------------------------------------------------- 4. models

def macro_f1(y, p, labels):
    scores = []
    for c in labels:
        tp = np.sum((p == c) & (y == c))
        fp, fn = np.sum((p == c) & (y != c)), np.sum((p != c) & (y == c))
        scores.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(scores))


def normalise(rows):
    """The app's own within-upload step (knee_demo.forest.normalise_within_upload), one recording at a time."""
    X = np.array([r["x"] for r in rows])
    out = np.empty_like(X)
    sessions = np.array([r["session_id"] for r in rows])
    for s in np.unique(sessions):
        idx = np.flatnonzero(sessions == s)
        out[idx] = forest.normalise_within_upload(X[idx], [rows[i]["segment_kind"] for i in idx])
    return out


def fit_forest(args):
    task, X, y, params, n_trees = args
    model = scratch.RandomForest(task, n_estimators=n_trees, max_depth=MAX_DEPTH, random_state=RANDOM_STATE, **params)
    return model.fit(X, y)


def node_count(model):
    return sum(len(t.left_) for t in model.trees_)


def class_probabilities(model, X):
    """Our forest's probabilities, reordered to the app's class order."""
    p = model.predict_proba(X)
    order = [list(model.classes_).index(c) for c in CLASSES]
    return p[:, order]


def apply_policy(p, threshold, gap):
    ranked = np.sort(p, axis=1)
    confident = (ranked[:, -1] >= threshold) & (ranked[:, -1] - ranked[:, -2] >= gap)
    return np.where(confident, np.array(CLASSES)[p.argmax(1)], "abstained")


def train_models(rows, workers, n_trees, log_table):
    labelled = [r for r in rows if r["label"] is not None]
    train = [r for r in labelled if r["split"] == "train"]
    val = [r for r in labelled if r["split"] == "validation"]
    Xtr, Xva = normalise(train), normalise(val)
    ytr, yva = np.array([r["label"] for r in train]), np.array([r["label"] for r in val])
    log(f"classifier: {len(train)} training segments, {len(val)} validation segments")

    jobs = [("classification", Xtr, ytr, p, n_trees) for p in CLASSIFIER_GRID]
    with ProcessPoolExecutor(min(workers, len(jobs))) as pool:
        fitted = list(pool.map(fit_forest, jobs))
    tuning = []
    for params, model in zip(CLASSIFIER_GRID, fitted):
        f1 = macro_f1(yva, model.predict(Xva), CLASSES)
        tuning.append({"head": "classifier", **params, "validation_macro_f1": f1, "nodes": node_count(model)})
        log(f"  classifier {params}: validation macro-F1 {f1:.3f}, nodes {node_count(model)}")
    allowed = [i for i, m in enumerate(fitted) if node_count(m) <= NODE_BUDGET]
    if not allowed:
        raise SystemExit("Every classifier exceeds the app's node budget; raise min_samples_leaf")
    best = max(allowed, key=lambda i: tuning[i]["validation_macro_f1"])
    classifier, classifier_params = fitted[best], CLASSIFIER_GRID[best]

    # Same settings without the within-upload step: shows what the normalisation buys (reported only).
    raw_model = fit_forest(("classification", np.array([r["x"] for r in train]), ytr, classifier_params, n_trees))
    raw_val_f1 = macro_f1(yva, raw_model.predict(np.array([r["x"] for r in val])), CLASSES)

    p_val = class_probabilities(classifier, Xva)
    policy_rows = []
    for t, g in POLICY_GRID:
        pred = apply_policy(p_val, t, g)
        kept = pred != "abstained"
        policy_rows.append({"threshold": t, "min_gap": g, "coverage": float(kept.mean()),
                            "accuracy_on_kept": float(np.mean(pred[kept] == yva[kept])) if kept.any() else 0.0})
    eligible = [r for r in policy_rows if r["coverage"] >= MIN_COVERAGE] or policy_rows
    policy = max(eligible, key=lambda r: (round(r["accuracy_on_kept"], 3), r["coverage"]))
    log(f"  policy: threshold {policy['threshold']}, gap {policy['min_gap']}, validation coverage "
        f"{policy['coverage']:.2f}, accuracy on kept {policy['accuracy_on_kept']:.3f}")

    # Regressor: healthy (baseline) sessions, repetition candidates that are reps of an exercise.
    def reg_rows(split):
        return [r for r in labelled if r["split"] == split and r["scenario_label"] == "baseline"
                and r["segment_kind"] == "repetition_candidate" and r["label"] in EXERCISES]
    rtr, rva = reg_rows("train"), reg_rows("validation")
    Rtr, Rva = np.array([r["x"] for r in rtr]), np.array([r["x"] for r in rva])
    Ttr = np.array([[r["min_angle"], r["rom"]] for r in rtr])
    Tva = np.array([[r["min_angle"], r["rom"]] for r in rva])
    jobs = [("regression", Rtr, Ttr, p, n_trees) for p in REGRESSOR_GRID]
    with ProcessPoolExecutor(min(workers, len(jobs))) as pool:
        regs = list(pool.map(fit_forest, jobs))
    for params, model in zip(REGRESSOR_GRID, regs):
        pred = model.predict(Rva)
        mae = float(np.mean(np.abs(peak(pred) - peak(Tva))))
        tuning.append({"head": "regressor", **params, "validation_peak_mae_deg": mae, "nodes": node_count(model)})
        log(f"  regressor {params}: validation peak-flexion MAE {mae:.1f} deg, nodes {node_count(model)}")
    allowed = [i for i, m in enumerate(regs) if node_count(m) <= NODE_BUDGET]
    best_r = min(allowed, key=lambda i: tuning[len(CLASSIFIER_GRID) + i]["validation_peak_mae_deg"])
    regressor, regressor_params = regs[best_r], REGRESSOR_GRID[best_r]
    ranges = np.column_stack([Rtr.min(0), Rtr.max(0)])
    margin = 0.05 * (ranges[:, 1] - ranges[:, 0])
    ranges = np.column_stack([ranges[:, 0] - margin, ranges[:, 1] + margin])
    log_table.extend(tuning)
    return {"classifier": classifier, "classifier_params": classifier_params, "regressor": regressor,
            "regressor_params": regressor_params, "policy": policy, "policy_table": policy_rows,
            "raw_feature_validation_macro_f1": raw_val_f1,
            "normalised_validation_macro_f1": tuning[best]["validation_macro_f1"],
            "ranges": ranges.tolist(), "train_counts": {c: int(np.sum(ytr == c)) for c in CLASSES},
            "regressor_training_segments": len(rtr),
            "regressor_mean_by_exercise": {e: Ttr[[r["label"] == e for r in rtr]].mean(0).tolist() for e in EXERCISES}}


def peak(outputs):
    outputs = np.asarray(outputs)
    return outputs[:, 0] + np.maximum(0.0, outputs[:, 1])


# ----------------------------------------------------------------------------- 5. export

def tree_lists(tree, classes=None):
    left, right = tree.left_.tolist(), tree.right_.tolist()
    leaf = [l == -1 for l in left]
    if classes is not None:
        order = [classes.index(c) for c in CLASSES]
        values = [[float(v[i]) for i in order] if is_leaf else None for v, is_leaf in zip(tree.value_, leaf)]
    else:
        values = [[float(v[0]), float(v[1])] if is_leaf else None for v, is_leaf in zip(tree.value_, leaf)]
    return {"children_left": [int(v) for v in left], "children_right": [int(v) for v in right],
            "feature_index": [int(v) for v in tree.feature_.tolist()],
            "threshold": [None if is_leaf else float(t) for t, is_leaf in zip(tree.threshold_.tolist(), leaf)],
            "leaf_value": values}


def independent_features(csv_path, items, calibration_s):
    """Recompute the 22 features from the CSV with plain NumPy (not the app's code), for the parity record."""
    with open(csv_path, encoding="utf-8") as handle:
        lines = list(csv.reader(handle))[7:]
    streams = {}
    for side, start in [("L", 0), ("R", 10)]:
        a = np.array([[float(r[start + 2]) / 1000] + [float(v) for v in r[start + 3:start + 6]] for r in lines])
        t = a[:, 0] - a[0, 0]
        r0 = np.median(a[t <= calibration_s, 1:], axis=0)
        streams[side] = (t, 100 * (a[:, 1:] / r0 - 1))
    out = []
    for item in items:
        t, z = streams[item["side"]]
        i0, i1 = np.searchsorted(t, item["start_s"]), np.searchsorted(t, item["end_s"])
        tt, zz = t[i0:i1 + 1], z[i0:i1 + 1]
        f = []
        for j in range(3):
            v = zz[:, j]
            f += [v.std(), np.percentile(v, 10), np.percentile(v, 90), np.ptp(v),
                  np.mean(np.abs(np.diff(v) / np.diff(tt))), np.mean(v[-5:]) - np.mean(v[:5])]
        for i, j in [(0, 1), (0, 2), (1, 2)]:
            a_, b_ = zz[:, i] - zz[:, i].mean(), zz[:, j] - zz[:, j].mean()
            d = np.linalg.norm(a_) * np.linalg.norm(b_)
            f.append(0.0 if d <= 1e-12 else float(a_ @ b_ / d))
        f.append(tt[-1] - tt[0])
        out.append(np.round(f, 9))
    return np.array(out)


def evidence_file(release, name, payload):
    path = release / "evidence" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    text = payload if isinstance(payload, str) else json.dumps(payload, indent=2, sort_keys=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    return {"path": f"evidence/{name}", "sha256": sha256_file(path)}


def source_commit():
    """Commit of the checkout, read from .git without needing the git program (absent in the app image)."""
    git = REPO / ".git"
    try:
        ref = (git / "HEAD").read_text().strip()
        if not ref.startswith("ref: "):
            return ref                                           # detached HEAD
        name = ref[5:]
        if (git / name).is_file():
            return (git / name).read_text().strip()
        for line in (git / "packed-refs").read_text().splitlines():  # refs packed by git gc or a fresh clone
            if line.endswith(" " + name):
                return line.split()[0]
    except OSError:
        pass
    return os.environ.get("SOURCE_COMMIT", "unknown")


def export_release(out, models, config, manifest, detector, tmp, n_trees, release_date, commit):
    release = out / "release"
    if release.exists():
        shutil.rmtree(release)
    (release / "fixtures").mkdir(parents=True)
    classes = list(models["classifier"].classes_)
    classifier_head = {"algorithm": "random_forest_classifier_v1", "n_features": 22, "classes": CLASSES,
                       "trees": [tree_lists(t, classes) for t in models["classifier"].trees_]}
    regressor_head = {"algorithm": "random_forest_min_rom_regressor_v1", "n_features": 22,
                      "target": "peak_flexion_deg", "outputs": ["min_angle_deg", "raw_rom_deg"],
                      "postprocessing": "mean_minimum_plus_nonnegative_mean_rom_v1", "units": "degrees",
                      "training_population": "healthy", "target_provenance": "simulated",
                      "trees": [tree_lists(t) for t in models["regressor"].trees_]}
    policy = {"version": "mean_leaf_probability_v1", "thresholds": [models["policy"]["threshold"]] * 4,
              "min_probability_gap": models["policy"]["min_gap"], "tie_policy": "abstain",
              "probabilities_calibrated": False, "evidence_ref": "decision_policy_evidence"}
    splits = {s: sorted({m["family_id"] for m in manifest if m["split"] == s}) for s in ["train", "validation", "test"]}
    provenance = {
        "source_commit": commit, "training_implementation": "manual_numpy_forest",
        "training_evidence_ref": "training_evidence", "adapter_code_hash": kb.adapter_code_hash(),
        "preprocessing_hash": digest_json(config), "feature_hash": digest_json(FEATURES),
        "runtime_versions": kb.runtime_versions(), "seeds": [RANDOM_STATE],
        "healthy_inclusion_definition": "Regressor: only repetition candidates from baseline-scenario simulated "
                                        "sessions (the cohort's healthy class); moderate and severe sessions excluded.",
        "target_derivation": "Minimum and range of the simulated knee angle (V2.3 generator) over the samples of "
                             "each app segment; peak flexion = minimum + max(0, range).",
        "participant_splits": {"train": ["P01", "P02", "P03", "P04", "P05", "P06"], "validation": ["P07"],
                               "test": ["P08"]},
        "synthetic_family_splits": splits, "negative_types": NEGATIVE_TYPES,
        "negative_evidence_ref": "negative_evidence", "evaluation_evidence_ref": "evaluation_evidence",
        "applicability": "Simulated sessions (V2.3 synthetic cohort, descended from six donor recordings) "
                         "stitched into full recordings with rest, ramps and a sinusoidal walking-like bout. "
                         "Assumes a short still pause between reps, a 1 s initial rest and about 100 Hz sampling. "
                         "Not validated on real patients; flexion targets are simulated."}
    # Parity fixtures: one healthy and one severe validation recording.
    val = [m for m in manifest if m["split"] == "validation"]
    picks = [next(m for m in val if m["scenario_label"] == "baseline"),
             next((m for m in val if m["scenario_label"] == "severe"), val[-1])]
    fixtures = []
    settings = settings_for(tmp)
    temp_bundle = {"format_version": kb.PAIR_VERSION, "bundle_id": "pending", "feature_schema_version":
                   "textile_features_v1", "feature_order": FEATURES, "classifier": classifier_head,
                   "regressor": regressor_head, "preprocessing": config, "decision_policy": policy,
                   "provenance": provenance, "parity": None}
    for entry in picks:
        target = release / "fixtures" / Path(entry["path"]).name
        shutil.copyfile(out / entry["path"], target)
        batch = raw.extract_features(raw.validate_and_segment(target, config, settings), config)
        check = independent_features(target, batch.items, config["calibration_window_s"])
        if not np.allclose(check, batch.values, rtol=1e-7, atol=1e-8):
            raise SystemExit(f"Feature parity failed for {target.name}")
        segments = forest.predict_batch(batch, temp_bundle)
        # Independent check of both heads with our own forests (not the app's traversal).
        scaled = forest.normalise_within_upload(batch.values, [i["segment_kind"] for i in batch.items])
        ours = class_probabilities(models["classifier"], scaled)
        for seg, p in zip(segments, ours):
            if seg["exercise"]["status"] == "predicted":
                app_p = [seg["exercise"]["probabilities"][c] for c in CLASSES]
                if not np.allclose(app_p, p, rtol=1e-7, atol=1e-8):
                    raise SystemExit("Classifier parity failed")
        flex = [(i, s) for i, s in enumerate(segments) if s["flexion"]["status"] == "predicted"]
        if flex:
            ours_peak = peak(models["regressor"].predict(batch.values[[i for i, _ in flex]]))
            if not np.allclose([s["flexion"]["value_deg"] for _, s in flex], ours_peak, rtol=1e-7, atol=1e-8):
                raise SystemExit("Regressor parity failed")
        fixtures.append({"id": target.stem, "path": f"fixtures/{target.name}", "sha256": sha256_file(target),
                         "purpose": "development", "items": batch.items, "features": batch.values.tolist(),
                         "segments": segments})
    bundle_id = f"synthetic-v2-3-rf-{release_date}-{digest_json([classifier_head, regressor_head])[:10]}"
    pair = {**temp_bundle, "bundle_id": bundle_id,
            "parity": {"rtol": 1e-7, "atol": 1e-8, "fixtures": fixtures, "startup_fixture_id": fixtures[0]["id"]}}
    pair = json.loads(json.dumps(pair))                         # plain lists/dicts/floats only
    paths = kb.export_models(pair, output_dir=release)
    hashes = kb.artifact_hashes(release)
    loaded = kb.load_models(release, hashes)                     # the app's own admission checks
    completed = kb.run_parity(loaded, release, settings)
    evidence = {
        "preprocessing_evidence": evidence_file(release, "preprocessing.json",
                                                {"detector_tuning_on_training_sessions": detector["table"],
                                                 "chosen": detector["best"], "config": config}),
        "decision_policy_evidence": evidence_file(release, "decision_policy.json",
                                                  {"validation_grid": models["policy_table"],
                                                   "chosen": models["policy"], "min_coverage": MIN_COVERAGE}),
        "negative_evidence": evidence_file(release, "negatives.json",
                                           {"types": NEGATIVE_TYPES, "training_counts": models["train_counts"],
                                            "note": "rest and transition ramps are added between simulated reps; "
                                                    "walking is a simulated ~1 Hz sinusoidal bout, not a "
                                                    "forward-modelled walk (kneeml/app_recordings.py)."}),
        "training_evidence": evidence_file(release, "training.json",
                                           {"implementation": "knee-rehab-ml/src/kneeml/scratch.py RandomForest "
                                                              "(NumPy CART, bootstrap, feature subsampling)",
                                            "script": "knee-rehab-ml/scripts/build_app_model.py",
                                            "source_commit": provenance["source_commit"], "n_trees": n_trees,
                                            "classifier_params": models["classifier_params"],
                                            "regressor_params": models["regressor_params"],
                                            "max_depth": MAX_DEPTH, "seed": RANDOM_STATE}),
    }
    write_json_file(release / "evidence-index.json", evidence)
    return {"bundle_id": bundle_id, "hashes": hashes, "paths": paths, "parity_fixtures": completed,
            "bundle": loaded, "evidence": evidence}


def add_evaluation_evidence(release, models, summary):
    """The provenance names evaluation_evidence; approval needs it resolved in evidence-index.json."""
    index_path = release / "evidence-index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    index["evaluation_evidence"] = evidence_file(release, "evaluation.json", {
        "validation_macro_f1_normalised": models["normalised_validation_macro_f1"],
        "validation_macro_f1_raw_features": models["raw_feature_validation_macro_f1"],
        "test_held_out_donor_P08": summary,
        "note": "End-to-end test through the app's own code on 30 held-out simulated recordings, used once."})
    write_json_file(index_path, index)


def write_json_file(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=float) + "\n", encoding="utf-8", newline="\n")


def write_csv_file(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


# ----------------------------------------------------------------------------- 6. end-to-end test + demo set

def _predict_one(job):
    out, entry, bundle, tmp = job
    config = bundle["preprocessing"]
    batch = raw.extract_features(raw.validate_and_segment(out / entry["path"], config, settings_for(tmp)), config)
    segments = forest.predict_batch(batch, bundle)
    streams = sidecar(out, entry)
    return entry, segments, ar.label_segments(batch.items, streams), rep_matches(batch.items, streams), streams


def evaluate(out, manifest, bundle, models, workers, tmp, reports):
    test = [m for m in manifest if m["split"] == "test"]
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(_predict_one, [(out, m, bundle, tmp) for m in test]))
    seg_rows, count_rows = [], []
    for entry, segments, labels, match, streams in results:
        for seg, lab in zip(segments, labels):
            seg_rows.append({"session_id": entry["session_id"], "scenario": entry["scenario_label"], "side": seg["side"],
                             "segment_id": seg["segment_id"], "kind": seg["segment_kind"],
                             "start_s": round(seg["start_s"], 3), "end_s": round(seg["end_s"], 3),
                             "true_label": lab["label"] or "ambiguous", "negative_kind": lab["negative_kind"],
                             "predicted": seg["exercise"]["label"] or "abstained",
                             "true_peak_deg": round(lab["min_angle"] + max(0.0, lab["rom"]), 2),
                             "predicted_peak_deg": (round(seg["flexion"]["value_deg"], 2)
                                                    if seg["flexion"]["status"] == "predicted" else "")})
        for side in "LR":
            truth = {e: len({r for r, l in zip(streams[side]["rep_id"], streams[side]["label"]) if r and l == e})
                     for e in EXERCISES}
            for e in EXERCISES:
                counted = sum(1 for s in segments if s["side"] == side and s["segment_kind"] == "repetition_candidate"
                              and s["exercise"]["label"] == e)
                count_rows.append({"session_id": entry["session_id"], "scenario": entry["scenario_label"], "side": side,
                                   "exercise": e, "true_reps": truth[e], "counted_reps": counted})
    y = np.array([r["true_label"] for r in seg_rows])
    p = np.array([r["predicted"] for r in seg_rows])
    known = y != "ambiguous"
    kept = known & (p != "abstained")
    confusion = {t: {q: int(np.sum((y == t) & (p == q))) for q in CLASSES + ["abstained"]} for t in CLASSES}
    per_class = {}
    for c in CLASSES:
        tp = np.sum(kept & (p == c) & (y == c))
        fp, fn = np.sum(kept & (p == c) & (y != c)), np.sum(kept & (p != c) & (y == c))
        per_class[c] = {"precision": float(tp / (tp + fp)) if tp + fp else 0.0,
                        "recall": float(tp / (tp + fn)) if tp + fn else 0.0, "support": int(np.sum(known & (y == c)))}
    majority = max(CLASSES, key=lambda c: models["train_counts"][c])
    flex = [r for r in seg_rows if r["predicted_peak_deg"] != "" and r["true_label"] in EXERCISES]
    healthy = [r for r in flex if r["scenario"] == "baseline"]
    base = {e: float(peak(np.array([models["regressor_mean_by_exercise"][e]]))[0]) for e in EXERCISES}

    def mae(rows, key):
        return float(np.mean([abs(key(r) - r["true_peak_deg"]) for r in rows])) if rows else None

    found, total = sum(r[3][0] for r in results), sum(r[3][1] for r in results)
    counts = np.array([[r["true_reps"], r["counted_reps"]] for r in count_rows])
    summary = {
        "test_sessions": len(test), "test_segments": len(seg_rows), "ambiguous_segments": int(np.sum(~known)),
        "rep_finder_recall": found / total, "reps_total": total,
        "coverage": float(np.sum(kept) / np.sum(known)),
        "accuracy_on_kept": float(np.mean(p[kept] == y[kept])),
        "macro_f1_on_kept": macro_f1(y[kept], p[kept], CLASSES),
        "macro_f1_abstained_counted_wrong": macro_f1(y[known], p[known], CLASSES),
        "majority_baseline_macro_f1": macro_f1(y[known], np.full(np.sum(known), majority), CLASSES),
        "per_class": per_class, "confusion": confusion,
        "rep_count_mean_abs_error": float(np.mean(np.abs(counts[:, 0] - counts[:, 1]))),
        "rep_count_exact_share": float(np.mean(counts[:, 0] == counts[:, 1])),
        "peak_flexion_mae_deg_healthy": mae(healthy, lambda r: r["predicted_peak_deg"]),
        "peak_flexion_baseline_mae_deg_healthy": mae(healthy, lambda r: base[r["true_label"]]),
        "peak_flexion_mae_deg_all_scenarios": mae(flex, lambda r: r["predicted_peak_deg"]),
        "peak_flexion_baseline_mae_deg_all_scenarios": mae(flex, lambda r: base[r["true_label"]]),
        "flexion_estimates": len(flex),
    }
    write_csv_file(reports / "test_segments.csv", seg_rows)
    write_csv_file(reports / "test_rep_counts.csv", count_rows)
    return summary, results


def demo_summary(key_rows, result_rows):
    """One line per demo recording: true vs counted reps per exercise, and segment accuracy."""
    rows = []
    for name in sorted({r["recording"] for r in key_rows}):
        key = [r for r in key_rows if r["recording"] == name]
        res = [r for r in result_rows if r["recording"] == name]
        known = [r for r in res if r["true_label"] != "ambiguous" and r["app_exercise"] != "uncertain"]
        row = {"recording": name, "scenario": key[0]["scenario"]}
        for e in EXERCISES:
            row[f"{e}_true"] = sum(r["exercise"] == e for r in key)
            row[f"{e}_counted"] = sum(r["app_exercise"] == e and r["kind"] == "repetition_candidate" for r in res)
        row["segments"] = len(res)
        row["uncertain"] = sum(r["app_exercise"] == "uncertain" for r in res)
        row["accuracy_on_answered"] = round(float(np.mean([r["app_exercise"] == r["true_label"] for r in known])), 3)
        rows.append(row)
    return rows


def write_demo(out, results, bundle_id):
    """The presentation set: test recordings the model never saw, with the answer key and the app's results."""
    demo = out / "demo"
    if demo.exists():
        shutil.rmtree(demo)
    (demo / "recordings").mkdir(parents=True)
    key_rows, result_rows = [], []
    for entry, segments, labels, match, streams in results:
        shutil.copyfile(out / entry["path"], demo / "recordings" / Path(entry["path"]).name)
        for side in "LR":
            rid, lab = np.array(streams[side]["rep_id"]), streams[side]["label"]
            for rep in sorted(set(rid.tolist()) - {""}):
                where = np.flatnonzero(rid == rep)
                angle = streams[side]["angle"][where]
                key_rows.append({"recording": Path(entry["path"]).name, "scenario": entry["scenario_label"],
                                 "side": side, "rep_id": rep, "exercise": lab[where[0]],
                                 "start_s": round(where[0] / ar.HZ, 2), "end_s": round(where[-1] / ar.HZ, 2),
                                 "peak_flexion_deg": round(float(angle.max()), 1)})
        for seg, l in zip(segments, labels):
            result_rows.append({"recording": Path(entry["path"]).name, "side": seg["side"],
                                "segment_id": seg["segment_id"], "kind": seg["segment_kind"],
                                "start_s": round(seg["start_s"], 2), "end_s": round(seg["end_s"], 2),
                                "app_exercise": seg["exercise"]["label"] or "uncertain",
                                "app_peak_flexion_deg": (round(seg["flexion"]["value_deg"], 1)
                                                         if seg["flexion"]["status"] == "predicted" else ""),
                                "true_label": l["label"] or "ambiguous"})
    write_csv_file(demo / "answer_key.csv", key_rows)
    write_csv_file(demo / "expected_app_results.csv", result_rows)
    write_csv_file(demo / "per_recording_summary.csv", demo_summary(key_rows, result_rows))
    # Drift-check folders (docs/APP_MODEL.md, "Monitoring"): two halves of the test set with the same class mix,
    # and the validation recordings. The reference must be data the model did not train on.
    monitoring = demo / "monitoring"
    for name in ["reference_test_half", "current_test_half", "reference_validation"]:
        (monitoring / name).mkdir(parents=True, exist_ok=True)
    for entry, *_ in results:
        number = int(entry["session_id"][-2:])
        half = "reference_test_half" if number <= 5 else "current_test_half"
        shutil.copyfile(out / entry["path"], monitoring / half / Path(entry["path"]).name)
    for path in sorted((out / "recordings" / "validation").glob("*.csv")):
        shutil.copyfile(path, monitoring / "reference_validation" / path.name)
    (demo / "README.md").write_text(
        f"# Demo set (model {bundle_id})\n\n"
        "Simulated test sessions (donor P08 descendants) that the model never saw in training or tuning.\n"
        "Upload any file from `recordings/` in the app. `answer_key.csv` lists the true reps (exercise, time,\n"
        "peak flexion); `expected_app_results.csv` is what the app returned for every segment when the release\n"
        "was built, so the result shown on the day can be checked against it.\n", encoding="utf-8", newline="\n")


# ----------------------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=PKG / "build" / "app_model")
    parser.add_argument("--reports", type=Path, default=PKG / "reports" / "app_model")
    parser.add_argument("--workers", type=int, default=max(1, int((os.cpu_count() or 2) * 0.85)))
    parser.add_argument("--trees", type=int, default=50)
    parser.add_argument("--quick", action="store_true", help="few sessions and trees, for a smoke test")
    # The release ID and the provenance record the build date and source commit, and both are stored inside the
    # model files. Passing the values a committed release records rebuilds that release byte for byte.
    parser.add_argument("--release-date", default=time.strftime("%Y%m%d"),
                        help="YYYYMMDD in the release ID (default: today)")
    parser.add_argument("--source-commit", default=None,
                        help="commit recorded in the provenance (default: the checkout's commit)")
    args = parser.parse_args()
    if not (len(args.release_date) == 8 and args.release_date.isdigit()):
        parser.error("--release-date must be YYYYMMDD")
    commit = args.source_commit or source_commit()
    started = time.time()
    out, reports = args.out.resolve(), args.reports.resolve()
    if args.quick:
        out, reports, args.trees = out.parent / (out.name + "_quick"), reports.parent / (reports.name + "_quick"), 10
    tmp = out / "tmp"
    log(f"build in {out} with {args.workers} workers; runtime {kb.runtime_versions()}")
    manifest = build_recordings(out, args.quick)
    best, table = tune_detector(out, manifest, args.workers, tmp)
    log(f"rep finder chosen: threshold {best['threshold_pct_per_s']} %/s, merge gap {best['merge_gap_s']} s")
    config = {**BASE_CONFIG, "activity_threshold_pct_per_s": best["threshold_pct_per_s"],
              "activity_merge_gap_s": best["merge_gap_s"]}
    rows, _ = segment_all(out, manifest, config, args.workers, tmp)
    log(f"segments: {len(rows)}")
    tuning = []
    models = train_models(rows, args.workers, args.trees, tuning)
    config["regression_feature_ranges"] = models["ranges"]
    release = export_release(out, models, config, manifest, {"best": best, "table": table}, tmp, args.trees,
                             args.release_date, commit)
    log(f"release {release['bundle_id']} exported and admitted by the app's checks; parity {release['parity_fixtures']}")
    summary, results = evaluate(out, manifest, release["bundle"], models, args.workers, tmp, reports)
    add_evaluation_evidence(out / "release", models, summary)
    write_demo(out, results, release["bundle_id"])
    write_csv_file(reports / "tuning.csv", [{k: v for k, v in r.items()} for r in tuning])
    write_csv_file(reports / "rep_finder_tuning.csv", table)
    full = {"bundle_id": release["bundle_id"], "model_hashes": release["hashes"],
            "runtime": kb.runtime_versions(), "adapter_code_hash": kb.adapter_code_hash(),
            "rep_finder": best, "classifier_params": models["classifier_params"],
            "regressor_params": models["regressor_params"], "trees": args.trees,
            "decision_policy": models["policy"], "training_segments": models["train_counts"],
            "regressor_training_segments": models["regressor_training_segments"],
            "validation_macro_f1_normalised": models["normalised_validation_macro_f1"],
            "validation_macro_f1_raw_features": models["raw_feature_validation_macro_f1"],
            "test": summary, "minutes": round((time.time() - started) / 60, 1)}
    write_json_file(reports / "summary.json", full)
    log("test:", json.dumps({k: v for k, v in summary.items() if k not in ("confusion", "per_class")}, indent=1))
    log(f"done in {full['minutes']} min")


if __name__ == "__main__":
    main()
