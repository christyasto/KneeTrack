# The deployed model: trained on the simulated cohort, through the app's own pipeline

`scripts/build_app_model.py` builds the model the web app runs, scores it end to end on held-out simulated
sessions, and writes the demo set for the presentation. Results: `reports/app_model/summary.json`.

## Why a separate build (and not the model study's table)

The model study (`run_synthetic_study.py`) compares models on repetitions that were cut in advance. In use,
the app gets one whole recording, finds the repetitions itself and computes the 22 features on what it found.
To train and judge the deployed model on the inputs it really gets, every simulated session is first turned into
a full recording in the app's upload format, and the app's own code does the rest.

## Pipeline

```
V2.3 simulated sessions (per-rep profiles)                         kneeml/app_recordings.py
  -> stitched recording per session: 1 s rest at R0, ramps, holds, a walking-like bout
  -> 44-column Static4ML CSV (the app's upload format)
  -> app: validate + find reps (textile_activity_v1) + 22 features    knee_demo/raw.py (the deployed code)
  -> label every segment from the known samples (exercise / none_detected / ambiguous)
  -> classifier input: z-score within the upload                     knee_demo/forest.py (the deployed code)
  -> our NumPy random forests                                         kneeml/scratch.py
       classifier: 4 classes (3 exercises + none_detected)
       regressor:  2 outputs (lowest knee angle, range of motion) -> peak flexion; healthy sessions only
  -> export, admission checks, parity fixtures, evidence              knee_demo/bundle.py (the deployed code)
  -> end-to-end test on the held-out test recordings + demo set
```

## Data split (simulated sessions, never people)

| Split | Sessions | Source |
|---|---|---|
| Train | 300 (100 baseline, 100 moderate, 100 severe) | V2.3 package profiles, donor groups P01-P06 |
| Validation | 30 (10 per class) | regenerated with the package's generator, donor group P07 |
| Test | 30 (10 per class) | regenerated with the package's generator, donor group P08; used once |

Validation and test sessions come from donor recordings that never enter training. They are the same sessions as
the package's `evaluation/heldout_synthetic_features.csv` (same generator and seeds), but with their samples kept.

## What is simulated on top of the V2.3 package

The V2.3 package has repetitions only. Between them the build adds, per leg:

- **rest**: the 1 s calibration window at the session's R0, and holds between reps (0.15% sensor noise);
- **transition**: smooth 2-3 s ramps from the end of one rep to the start of the next;
- **walking**: one 8-12 s walking-like bout (about 1 Hz sinusoidal resistance change; not a forward-modelled walk).

These are the "none_detected" examples. They are simple and clearly labelled as simulated.

## Choices, and on what data each was made

| Choice | Options | Chosen on |
|---|---|---|
| Rep finder threshold and merge gap | 4 x 4 grid (`DETECTOR_GRID`) | every 10th training session: share of true reps found (overlap of at least 50%) |
| Classifier leaf size, features per split | 2 x 2 grid | validation macro-F1 (4 classes) |
| Abstention rule (min probability, min gap) | 3 x 3 grid | validation: best accuracy on answered segments while answering at least 90% |
| Regressor leaf size, features per split | 2 x 2 grid | validation peak-flexion MAE (healthy sessions) |

Every forest is our own NumPy CART forest (`scratch.RandomForest`), at most depth 30 and within the app's
250,000-node limit. scikit-learn is not used in the build.

## Results (build of 25 Nov 2026, release `synthetic-v2-3-rf-20261125-967015f5f8`)

Chosen settings: rep finder 15 %/s with a 0.6 s merge gap (found 902 of 910 training reps); classifier 50 trees,
leaf size 15, half the features per split; abstain unless the top probability is at least 0.55 and 0.2 above the next;
regressor 50 trees, leaf size 3, all features. Trained on 21,532 segments (13,160 of them none_detected).

**Test: 30 held-out simulated sessions (donor group P08), 2,454 segments, used once.**

| What | Result | Baseline |
|---|---|---|
| True reps the app's rep finder found (overlap at least 50%) | 96.5% of 930 | - |
| Segments the app answered (not "uncertain") | 90.9% | - |
| Accuracy on answered segments (4 classes) | 0.925 | - |
| Macro-F1 on answered segments | 0.84 | majority class: 0.19 |
| Macro-F1 with "uncertain" counted as wrong | 0.77 | majority class: 0.19 |
| Validation macro-F1, within-upload scaling vs none (same settings) | 0.86 vs 0.73 | - |
| Rep count error per session, leg and exercise (mean absolute) | 2.1 reps (true count about 5) | - |
| Peak flexion error, healthy sessions (MAE) | **14.9 deg (worse than the baseline)** | average for the true exercise: 10.7 deg |

Per class on answered segments: heel slide precision 0.78 / recall 0.98; seated knee extension 0.91 / 0.76;
sit-to-stand 1.00 / 0.53; none_detected 0.96 / 1.00. Full confusion matrix: `reports/app_model/summary.json`.

**Read these honestly:**

- Recognising the exercise works (0.93 accuracy on answered segments; scaling within the upload is what makes it
  work, 0.86 vs 0.73 on validation, the same finding as the model study).
- **Sit-to-stand is the weak class**: a third of its segments are called heel slide, and in severe sessions sit-to-stand
  reps are often called seated knee extension. So sit-to-stand is undercounted (on average 2.4 of 5 counted).
- **The flexion estimate does not beat the simple baseline on the held-out donor groups.** It overestimates sit-to-stand
  peak flexion by about 18 deg on both the validation (P07) and the test (P08) donor group, and the test group's seated
  knee extensions really peak lower (61 deg vs about 75 deg for the others), which the model cannot know from the
  textile signal. On validation the MAE is 10.2 deg. The model study (leave one donor group out within the training
  cohort) did beat its baseline (10.3 vs 13.7 deg); this end-to-end test on new donor groups is the harder and more
  honest check. Note the baseline here is given the true exercise, which the app does not know.

## Running it

The release must be built in the same Python/NumPy as the app image (3.11.18 / 2.4.4), so run it in the image:

```powershell
docker build --target production -t knee-demo:local deploy/knee-demo
docker run --rm --user 0 -v "${PWD}:/repo" -w /repo/knee-rehab-ml -e PYTHONPATH=/repo/deploy/knee-demo:/repo/knee-rehab-ml/src --entrypoint python knee-demo:local scripts/build_app_model.py
```

About 8 minutes on 16 CPU threads. `--quick` runs a small smoke build in under a minute.
Outputs in `build/app_model/` (not committed, about 700 MB): `recordings/`, `release/` (the model files, fixtures, evidence),
`demo/` (the presentation set). Tables in `reports/app_model/`. The approved copy of this release is committed at
`deploy/knee-demo/release/`, so the app runs without rebuilding.

## Monitoring: drift checks with this release

The build also writes drift-check folders to `build/app_model/demo/monitoring/`. `deploy/knee-demo/ops/drift_demo.py`
runs four comparisons through `ops/drift_check.py` (it needs the approved release and runs in the app image) and gives
each a verdict, Stable / Changing / Drift Detected. Run 1 Dec 2026:

| Comparison | Reference -> current | Verdict and what flags it |
|---|---|---|
| A. Same population | test sessions 1-5 of each class (15) -> sessions 6-10 (15) | **Stable**: no feature moved; AUC 0.49; "uncertain" 9.6% -> 10.3% |
| B. Sensor wear (SIMULATED) | as A, current copies creep +10%/min | **Drift Detected**: creep 17 -> 32 %/min; 7 features, mainly p10/p90; AUC 0.90 |
| C. New donor group | 30 validation (P07) -> 30 test (P08) recordings | **Drift Detected**: 15 of 22 features; AUC 0.82; sensors and "uncertain" rate unchanged |
| D. Noisy sensor (SIMULATED) | as A, current with 3% extra noise | **Drift Detected**: "uncertain" 9.6% -> 47%; 13 features; AUC 1.00 |

It also writes a SIMULATED seven-week timeline of growing brace wear (weeks 1-3 Stable, week 4 Changing on sensor
health alone, weeks 5-6 Drift Detected, week 7 Stable after the brace is replaced), shown on the app's Drift scenarios tab.

C was "mild drift" with the earlier segment-level version (25 Nov). The recording-level shuffle test and the
all-features check show the new donor group is clearly different, which agrees with the flexion error on new donors
above. Method, thresholds and the playbook: `deploy/knee-demo/ops/README.md` section 4.

The reference must be data the model did not train on. A first attempt with training recordings as the reference
flagged even clean new data (abstention 1.8% on training data against about 10% on new data).

From the repository root (PowerShell), about 4 minutes; then open `.../monitoring/reports/index.html`:

```powershell
docker run --rm --user 0 --network none -v "${PWD}\deploy\knee-demo\ops:/app/ops:ro" -v "${PWD}\deploy\knee-demo\release:/release:ro" -v "${PWD}\knee-rehab-ml\build\app_model\demo\monitoring:/mon" -w /app --entrypoint python knee-demo:local ops/drift_demo.py --release /release --monitoring /mon --out /mon/reports
```

## Installing the release in the app and the demo set

See `deploy/knee-demo/docs/model-handoff.md` for verify and approve. The demo set (`build/app_model/demo/`) holds the
30 test recordings, `answer_key.csv` (true reps: exercise, time, peak flexion) and `expected_app_results.csv`
(what the app returned for every segment when the release was built), so results shown on the day can be checked.

## Limits (state these in the report)

- Everything is simulated: the reps (V2.3) and what lies between them (rest, ramps, walking-like bout).
- The rep finder assumes a short still pause between reps, which the stitching provides.
- The flexion targets are simulated knee angles; the regressor is trained on healthy (baseline) sessions only.
- Probabilities are not calibrated; the abstention rule only sets aside low-confidence segments.
