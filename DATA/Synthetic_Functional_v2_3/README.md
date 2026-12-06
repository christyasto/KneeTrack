# V2.3: one dataset for exercise and severity demonstrations (unpaired donors)

> **V2.3 (25 Nov 2026).** Same generator, donors, class design and counts as V2.2; only the **timing of healthy
> movement** changed, so that healthy synthetic reps move at the recorded speed:
>
> | Setting (`config.json`) | V2.2 | V2.3 |
> |---|---|---|
> | `baseline_speed_multiplier` | 0.9-1.6 (on average 1.37x slower than recorded) | 0.85-1.15 (centred on recorded speed) |
> | `slow_baseline_probability` | 0.25 | 0.15 (slower healthy movers, e.g. older people) |
> | `slow_baseline_multiplier` | 1.3-2.0 | 1.15-1.45 |
>
> Moderate and severe slowing (1.1-1.5x and 1.3-2.0x, plus a pause at the turn) is applied on top, unchanged, so
> the order healthy < moderate < severe in rep duration (and the reverse in range of motion) is kept.
> Effect on healthy rep duration vs the recordings (standardised mean difference): heel slide 2.2 -> 0.6,
> seated extension 0.8 -> 0.2, sit-to-stand 2.9 -> 0.7. Session IDs use the `V23` prefix. `prepared/` is copied
> unchanged from V2.2 (only the stored config hash was updated, as `prepare()` does not use the timing settings).
> Rebuilt with `python generate_cohort.py` then `python demo_models.py train`; all 30 batches PASS and the 15
> package tests pass. Text below this note is inherited from V2.2 unless it says otherwise.

Version functional-scenarios-v2.2.0, created 2026-11-24. This is a separate, reproducible successor to v2.0. Original data, v1 and v2.0 remain unchanged.

**Session design:** every session is generated independently and, for each session number, the baseline, moderate and severe sessions use three different donors. Each class stays balanced over the six training donors. See METHOD.md, section "Session design". Use this package's data together; do not mix classes from v1 or v2.0 with v2.2.

## What it supports

| Demonstration | Classes | Recommended feature table |
| --- | --- | --- |
| Exercise recognition at observed baseline | Heel slide / seated knee extension / sit-to-stand | combined/exercise_baseline_features.csv |
| Exercise recognition across simulated conditions | Same three exercises | combined/exercise_all_scenarios_unique_features.csv |
| Severity scenario classification | Baseline / moderate / severe, separately for heel slide and seated extension | combined/severity_features.csv or the two exercise-specific severity tables |

There are **100 baseline + 100 moderate + 100 severe synthetic sessions**, in 30 batches of ten. These are 300 unpaired simulated sessions descended from six real donors (16-17 sessions per donor per class). They are not 300 independent volunteers.

Sit-to-stand is included in exercise recognition. Its severity is **not_modelled**, because the source data do not justify a knee-excursion-only impairment grade. Its donor excursion is preserved in every scenario. Walking is outside this package's three-class task.

## Files

- METHOD.md: generation, consistency with the baseline class, R0 convention, transformations and scientific limitations.
- COHORT_REPORT.md: not included in this repository copy. Exact counts and QA results are in combined/validation_summary.json and each batch's validation_report.json; measured model results are in evaluation/results.json.
- AGENT_HANDOFF.md: instructions for future continuation.
- SCENARIO_PROFILE_REVIEW.png: one delivered session per class (different donors). Recreate with `python render_review.py` (needs requirements-review.txt).
- Checksums: each batch's manifest.json stores the SHA-256 of its profiles, features and repetitions and of the generator, config and prepared files; `python validate_v2.py --batch <folder>` checks them. (The package-wide package_checksums.json and preservation_check.json are not included in this repository copy.)
- baseline_batch_001 through baseline_batch_010, and equivalent moderate/severe folders: profile CSVs, features, annotations and checksums.
- combined/features_all.csv: complete 8,976 repetition rows (V2.3); there are no duplicate rows, so this equals the all-scenarios table.
- combined/exercise_all_scenarios_unique_features.csv: 8,976 rows (name kept for compatibility; nothing to deduplicate).
- combined/severity_features.csv: 6,000 eligible rows; excludes sit-to-stand.
- combined/repetitions_all.csv and sessions.csv: detailed labels, transformations and donor lineage.
- prepared/real_baseline_features.csv: consistently processed real references, with P01-P06 train, P07 validation and P08 test.
- models/demo_models.json: one three-class exercise model and two three-class severity heads, serialized as plain JSON.
- evaluation/results.json: separate real-exercise and synthetic-scenario metrics, confusion matrices and feature ablations.
- evaluation/heldout_synthetic_features.csv: evaluation-only P07/P08 descendants; never merge into the training cohort.

Only the 22 names in generate_v2.FEATURE_NAMES are predictors. Labels, IDs, angles, affected flags, retained excursion and donor identifiers are metadata or targets. **All model training and inference use NumPy and standard Python only.**

## Run the demonstrations

Recorded runtime: Python 3.10.12 and NumPy 2.2.6 (PCG64 streams replay identically across NumPy versions). No new installation is needed if these are already available.

```powershell
# Train models and reproduce the documented evaluation.
python demo_models.py train

# Predict exercise, then route to the matching severity head.
# A predicted sit-to-stand returns severity=not_modelled.
python demo_models.py predict --features combined/exercise_all_scenarios_unique_features.csv --out predictions.csv

# Check implementation and generation.
python -m unittest test_v2 test_models -v
python validate_v2.py --batch severe_batch_001 --replay
python assemble_v2.py

# Reproduce a delivered batch in a NEW folder.
python generate_v2.py generate --category severe --start 1 --count 10 --out severe_reproduced
python validate_v2.py --batch severe_reproduced --replay
```

To regenerate every batch in a clean package, use generate_cohort.py. It resumes only after validating existing batches and refuses to repair incomplete/mismatched outputs silently. Prepared templates support generation and model demonstrations without the original XLSX files. Rebuilding templates with `python generate_v2.py prepare` requires the adjacent Synthetic_Observed_v1 folder, which holds the original recordings and is not published; everything else runs from this folder.

The feature interface expects presegmented repetitions and a consistent source/session R0 calibration. It does not provide a live repetition detector, raw four-board/44-column IMU output, or a diagnosis. Output probabilities are not calibrated clinical confidence scores.

## Reading the evidence

The two real evaluation donors are assessed separately. Synthetic severity tests use their source movement templates with the renderer calibrated only on P01-P06. That tests generalization across donors **within the simulator**; it does not validate recognition of real impairment. One test donor is far too little evidence for a population accuracy claim.

Duration-only and textile-only baselines are reported alongside the complete severity model. The report retains weaker results and does not alter generator settings to improve classification scores. Same-pipeline generation fixes the identified v1/v2 inconsistencies, but does not prove physiological validity.
