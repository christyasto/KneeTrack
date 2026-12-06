# Model release format

A model release is two plain-data model files plus evidence, built for this app by
`knee-rehab-ml/scripts/build_app_model.py` (see `knee-rehab-ml/docs/APP_MODEL.md`). The format was first designed
for training notebooks, which is why some field and schema names below say "notebook" or "Colab"; the rules are
the same whatever builds the files.

## Required model files

| Exact filename | Contents |
| --- | --- |
| random_forest_classifier.pkl | Manually implemented random forest classifier with ordered classes heel_slide, seated_knee_extension, sit_to_stand, none_detected |
| random_forest_regressor.pkl | Manually implemented two-output random forest regressor: minimum angle and raw ROM, in degrees |

Export compatible plain-data files and train all four classes. Admission rejects serialized estimator objects and legacy three-class forests.

## Responsibilities

The model builder implements and trains the forests using Python/NumPy and standard-library code, without sklearn or other ML libraries. They supply fitted parameters, representative negative examples, participant/family splits, healthy-regressor cohort inclusion, target derivation, training-code evidence and independent prediction expectations. Training is not part of this web project.

The web repository provides the shared raw adapter, feature extractor, plain-data validators/export helper, NumPy inference, output conversion, release tools and tests. Repository-owned approval, raw fixtures, evidence records and runtime records are assembled around the two model files. No third manifest/configuration export is required.

A metadata declaration does not prove manual training or healthy-only inclusion. Those facts require review of the actual training code/data selection and referenced evidence.

## Export interface

~~~python
from knee_demo.raw import validate_and_segment, extract_features
from knee_demo.bundle import export_models

# pair is an in-memory dictionary built from the MANUALLY trained forests.
# Its preprocessing/decision/provenance/parity values come from real evidence.
pair["format_version"] = "knee_rf_pair_v2"
paths = export_models(pair, output_dir="colab_export")
# paths["classifier"] ends with random_forest_classifier.pkl
# paths["regressor"] ends with random_forest_regressor.pkl
~~~

Importing the helper does not train anything. Do not use pickle.dump on custom forest instances, sklearn estimators, callables or NumPy arrays. Convert arrays to finite Python lists before calling the helper. Export into a new directory, transfer both files, and install them together as one immutable release.

The in-memory pair has exactly these keys:

~~~text
format_version, bundle_id, feature_schema_version, feature_order,
classifier, regressor, preprocessing, decision_policy, provenance, parity
~~~

format_version is knee_rf_pair_v2; feature_schema_version is textile_features_v1. Use the exact 22 ordered names in knee_demo.schemas.FEATURES.

Each persisted file has exactly these keys:

~~~text
format_version, artifact_kind, bundle_id, feature_schema_version,
feature_order, model, preprocessing, decision_policy, provenance, parity
~~~

The on-disk format_version is knee_rf_artifact_v2. artifact_kind is classifier or regressor and must match the filename. model is the corresponding forest dictionary. All other fields must be identical across both files. Different IDs, preprocessing, provenance, feature order, policy or parity reject the pair.

## Forest representations

Classifier model:

~~~python
{
    "algorithm": "random_forest_classifier_v1",
    "n_features": 22,
    "classes": ["heel_slide", "seated_knee_extension",
                "sit_to_stand", "none_detected"],
    "trees": fitted_classifier_tree_lists,
}
~~~

Regressor model:

~~~python
{
    "algorithm": "random_forest_min_rom_regressor_v1",
    "n_features": 22,
    "target": "peak_flexion_deg",
    "outputs": ["min_angle_deg", "raw_rom_deg"],
    "postprocessing": "mean_minimum_plus_nonnegative_mean_rom_v1",
    "units": "degrees",
    "training_population": "healthy",
    "target_provenance": "simulated",  # or reference_derived / measured, truthfully
    "trees": fitted_regressor_tree_lists,
}
~~~

Target provenance must describe the actual labels. Simulated labels are permitted and are disclosed. Healthy-only regressor training remains required; no inference about the uploader's health follows from it.

Each tree has equally sized children_left, children_right, feature_index, threshold and leaf_value lists. Internal nodes have two distinct valid children, feature_index 0–21, a finite threshold and null leaf_value. Leaves have children_left=children_right=feature_index=-1 and threshold=null. Classifier leaf_value is four probabilities in the declared order. Regressor leaf_value is [minimum_angle, raw_ROM], with two finite numbers.

Route left when feature <= threshold. Average reached leaf probability vectors equally across trees. Apply the frozen four-class decision policy; uncertainty remains separate from the trained none_detected class.

## Peak-flexion conversion and API output

First average the two regressor outputs across trees:

~~~text
mean_minimum = mean(tree_minimum_predictions)
mean_raw_ROM = mean(tree_ROM_predictions)
ROM = max(0, mean_raw_ROM)
peak_flexion_deg = mean_minimum + ROM
~~~

Apply the nonnegative-ROM operation AFTER averaging, once per eligible repetition. Do not clip each tree's ROM or replace each leaf with its own derived peak: these operations are not generally equivalent.

Example: tree outputs [10,-20] and [20,10] give mean outputs [15,-5], ROM=0 and peak=15 degrees. Per-tree clipping would incorrectly give 20 degrees. The positive example [15,70] gives peak=85 degrees; 70 is ROM, not peak.

The public flexion contract retains target=peak_flexion_deg, value_deg, status, training_population and target_provenance. The returned value is the derived peak, not ROM. No new public minimum/ROM fields are introduced. Existing CSV columns, summaries, null/abstention and eligibility rules remain unchanged. Only confident supported-exercise repetition candidates inside the declared applicability ranges are regressed; negative, uncertain and background windows retain null flexion.

Invalid shape, nonfinite values and overflow fail inference. There is no further clipping of minimum angle or peak. The conversion is validated mathematically and in software; those checks do not prove angle accuracy or clinical validity.

## Rep finder and classifier input (added 25 Nov 2026)

`preprocessing.version` selects the rep finder:

| Version | How a repetition candidate is found | Extra settings |
| --- | --- | --- |
| `textile_cycles_v1` | valley, peak, valley of the smoothed central channel, with a prominence threshold | none |
| `textile_activity_v1` | a burst of signal change: the summed absolute rate of change of the three smoothed channels (% of R0 per second) is above `activity_threshold_pct_per_s`; bursts closer than `activity_merge_gap_s` are joined, so a pause at the turn of a rep stays inside it. Assumes a short still pause between reps | `activity_threshold_pct_per_s`, `activity_merge_gap_s` |

`preprocessing.classifier_normalisation` (default `none`) can be `within_upload_repetition_zscore_v1`: before the classifier, each feature is z-scored with the mean and standard deviation of that upload's repetition candidates (both legs together; background windows use the same statistics). This removes each session's sensor offset (brace fit, R0 level). The regressor and the applicability ranges always use the unscaled features.

The release built by `knee-rehab-ml/scripts/build_app_model.py` (simulated V2.3 cohort, our NumPy forests) uses `textile_activity_v1` with `within_upload_repetition_zscore_v1`. See `knee-rehab-ml/docs/APP_MODEL.md`.

## Shared preprocessing and evidence

Use knee_demo.raw.validate_and_segment and extract_features with the same frozen configuration in training preparation and serving. They preserve the 44-column raw format, per-side Arduino time, session/channel R0, 22 textile features and nine-decimal rounding. The current textile_cycles_v1 detector is an implemented candidate, not a scientifically validated detector.

The notebook owner and application owner must validate calibration, segmentation, background windows, representative negatives and confidence/applicability thresholds using development evidence. Prepared features with matching names alone are insufficient. Preserve participant and synthetic-family separation; do not tune against reserved test subjects.

Provenance includes training_implementation=manual_numpy_forest and training_evidence_ref, in addition to source_commit, code/config/feature hashes, exact runtime versions, seeds, inclusion definition, target_derivation, split membership, negative_types, negative/evaluation evidence references and applicability.

Generate the nested configuration schemas with:

~~~sh
python -m knee_demo.release schema
~~~

See docs/notebook-config.schema.json and docs/notebook-artifacts.schema.json. bundle.py and forest.py perform the authoritative cross-field/tree validation.

Both files duplicate the same embedded parity record: rtol=1e-7, atol=1e-8, startup_fixture_id and development fixtures with raw path/hash, expected items/features/segments. Include independent raw-to-feature and both-head expectations. A startup fixture must exercise a supported exercise and derived peak. Expected outputs must be independent of a second call to the serving predictor.

Bounds: at most 256 trees and 250,000 total nodes per head, depth at most 32, and at most 64 MiB COMBINED serialized model bytes. Plain dict/list/string/bool/int/finite-float/null only.

## Application release assembly

Place both files and referenced repository-owned evidence/fixtures in a fresh release directory. Obtain both approved SHA-256 values through the trusted release channel. Verify both:

~~~sh
python -m knee_demo.release verify --classifier-sha256 CLASSIFIER_SHA256 --regressor-sha256 REGRESSOR_SHA256
~~~

Run verification and approval in the same Python/NumPy runtime as the target image, with KNEE_RELEASE_DIR set to the staging release directory and that directory writable by the reviewer process. In the commands below, /release is the example release directory.

After reviewing the actual training implementation, healthy inclusion, target derivation, raw preprocessing, negative data and validation:

~~~sh
python -m knee_demo.release approve --classifier-sha256 CLASSIFIER_SHA256 --regressor-sha256 REGRESSOR_SHA256 --operator REVIEWER --reference REVIEW_RECORD --image OBSERVED_IMAGE_ID_OR_DIGEST --evidence-index /release/evidence-index.json --reviewed-science
~~~

approval.json and full-parity.json pin a model_hashes object keyed by BOTH exact filenames. Evidence references include training_evidence_ref; each must resolve to a reviewed relative file/hash in evidence-index.json. Preserve both artifacts in archives and rollback the whole release, never one file.

Startup and each worker load validate both hashes, filenames/kinds, shared metadata, code/runtime and evidence. A matching filename alone is insufficient. Sign-in/history remain available while a compatible production pair is absent. The isolated test harness uses labelled handwritten forests and synthetic signals; normal operation refuses its test approval.
