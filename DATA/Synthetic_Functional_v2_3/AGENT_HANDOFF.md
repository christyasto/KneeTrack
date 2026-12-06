# Continuation contract (written for V2.2; applies unchanged to V2.3 except the healthy timing in README.md)

100 baseline, 100 moderate and 100 severe unpaired sessions in a common three-exercise representation. For each session number the three classes use different donors; each class is balanced over P01-P06. Do not silently mix with v1 or v2.0, overwrite frozen batches, or count synthetic sessions as independently recruited participants (all descend from six donors).

## Task boundaries

- Exercise target: heel_slide, seated_knee_extension, sit_to_stand.
- Severity target: baseline, moderate, severe; only heel_slide and seated_knee_extension are eligible.
- Every sit_to_stand repetition has severity_eligible=0, affected=0, movement_label=not_modelled, retained_excursion=1 and extra_dwell_s=0. This is enforced in code and tests.
- scenario_label describes the session. Unaffected eligible repetitions are baseline even in moderate/severe sessions.
- The two tasks are separate. Do not build a nine-class exercise-by-severity Cartesian product with invented sit-to-stand labels.

## Data contract

Use the common renderer, source-session R0 normalization, near-100-Hz endpoint-inclusive time grid, four-decimal resistance precision and fixed FEATURE_NAMES for every class. Keep sessions unpaired: per-class random streams and the per-class donor rotation (donor_offset_per_class) must stay; assemble_v2.py enforces distinct donors per session number and donor balance per class. The template set has 359 repetitions from eight donors; main generation and calibration use P01-P06 only.

combined/exercise_all_scenarios_unique_features.csv equals features_all.csv (no copies to remove). Keep donor ancestry together in any later split. Main exports are training-only. evaluation/heldout_synthetic_features.csv contains P07/P08 evaluation-only descendants with explicit split labels and is not additional training data.

## Evidence and models

The package includes NumPy softmax models with fixed alpha=0.01 and 1,200 iterations, an exercise routing demonstration and JSON model storage. Read evaluation/results.json before describing performance (COHORT_REPORT.md is not included in this repository copy). Duration-only severity can outperform the complete feature model. Do not claim validated clinical severity, clear augmentation benefit or population accuracy.

The renderer transports donor residuals under altered movement. This is an unvalidated assumption; held-out baseline reconstruction error remains substantial. No score-based reseeding, range adjustments or exclusion of difficult repetitions is permitted without an explicit new version and methodological justification.

## Reproduction and extension

Run the commands in README.md. Generator/config/templates/models/output hashes are part of manifests. generate_cohort.py resumes only valid matching batches. Any change to generator assumptions or preprocessing needs a new version and regeneration of all class branches. The 100/100/100 count is fulfilled; do not add further sessions unless requested.

Next unused session numbers would start at 101 in each category, but frozen count expectations and documentation must be revised consistently in a separately versioned extension. Original v1 and v2.0 remain provenance references.
