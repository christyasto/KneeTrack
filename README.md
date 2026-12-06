# AI-assisted knee rehabilitation monitoring

SUTD 61.501 Production Ready Machine Learning, group project, 2026. Theme: AI for Social Good.

A knitted smart knee brace has three textile stretch sensors per knee (lateral, central, medial). From these sensor
readings alone, the system:

1. **recognises the exercise** in each repetition: heel slide, seated knee extension or sit-to-stand, or "no exercise"
   (rest, walking, transitions), and says "uncertain" when it is not confident;
2. **counts repetitions per leg** and **estimates peak knee flexion** for each one;
3. shows the results to the **patient** and their **physiotherapist** in a secure web app.

No deep learning is used: all models are our own NumPy implementations, checked against scikit-learn.

## Data: simulated sessions

The project's dataset is the **simulated cohort V2.3** in [`DATA/Synthetic_Functional_v2_3/`](DATA/Synthetic_Functional_v2_3/)
(generator, method and checks included). It is always described as simulated sessions, not people.

| Split | Sessions | Source | Used for |
|---|---|---|---|
| Train | 300 (100 healthy, 100 moderate, 100 severe) | descended from donor groups P01-P06 | fitting |
| Validation | 30 | donor group P07, never in training | choosing settings |
| Test | 30 | donor group P08, never in training or tuning | final score, once; also the demo set |

## Pipeline

```
simulated sessions ─► model study (7 classifiers, 3 regressors vs baselines) ─► best model: random forest on
   (V2.3)              knee-rehab-ml/scripts/run_synthetic_study.py     session-normalised features
        │
        └─► deployed-model build, through the app's own code ─► model release ─► verify (automatic) ─► approve (a person)
            knee-rehab-ml/scripts/build_app_model.py             2 plain-data files + evidence + parity fixtures
                                                                                  │
patient uploads CSV ─► web app (Caddy HTTPS ─► FastAPI ─► worker: find reps, 22 features, forests) ─► results
                       deploy/knee-demo                                    │
                       monitoring: /v1/metrics, JSON logs, drift check (Stable/Changing/Drift Detected), Locust load test, smoke test
CI: GitHub Actions on every pull request (tests, Docker builds, model-approval lock, end-to-end smoke test)
```

## What is in this repository

| Folder | What it is | Start here |
|---|---|---|
| [`DATA/Synthetic_Functional_v2_3/`](DATA/Synthetic_Functional_v2_3/) | The dataset and its generator | its `README.md` and `METHOD.md` |
| [`knee-rehab-ml/`](knee-rehab-ml/) | **Modelling.** Our NumPy models (`src/kneeml/scratch.py`), the model study, the deployed-model build, results | [`knee-rehab-ml/README.md`](knee-rehab-ml/README.md) |
| [`knee-rehab-ml/notebooks/`](knee-rehab-ml/notebooks/) | **Notebooks.** `model_study.ipynb` (model comparison, tuning, failures, bias audit) and `model_walkthrough.ipynb` (the deployed model, run through the app's own code) | either notebook |
| [`deploy/knee-demo/`](deploy/knee-demo/) | **Deployed product.** FastAPI app and browser UI, SQLite, Docker Compose, Caddy HTTPS. Runs only an approved, hash-locked model release | [`deploy/knee-demo/README.md`](deploy/knee-demo/README.md) |
| [`deploy/knee-demo/ops/`](deploy/knee-demo/ops/) | **Operations.** Smoke test, model-approval lock, Locust load test, metrics endpoint, NumPy drift check | [`ops/README.md`](deploy/knee-demo/ops/README.md) |
| [`.github/workflows/ci.yml`](.github/workflows/ci.yml) | **CI** on every pull request and push to `main` | - |
| `Academic Report/` | The project report (PDF), added at submission | - |

The earlier pipeline trained on the eight recorded volunteers (raw recordings, R6 Colab notebooks, IMU-segmented
analysis) is not part of the published project, and raw participant recordings are not published.

## Results

**Model study** (pre-cut repetitions; settings tuned over 7 held-out groups; test used once):

| Task | Best model | Test | Baseline |
|---|---|---|---|
| Exercise (3 classes), macro-F1 | Random forest, session-normalised | **0.87** | majority 0.18; duration only 0.52 |
| Severity, heel slide, macro-F1 | Random forest | **0.74** | duration only 0.67 |
| Severity, seated knee extension, macro-F1 | Softmax regression | 0.62 | duration only **0.67** |
| Range of motion, MAE | Ridge regression | **9.2°** | mean per exercise 13.7° |

**Deployed model** (whole recordings through the app's own code; 30 held-out test recordings, once):

| What | Result | Baseline |
|---|---|---|
| True repetitions found by the app's rep finder | 96.5% | - |
| Exercise or no exercise (4 classes), macro-F1 on answered segments (91% answered) | **0.84** (accuracy 0.93) | majority 0.19 |
| Peak flexion MAE, healthy sessions | 14.9° | **10.7°** (average for the exercise) |

Known weak points: sit-to-stand is often called heel slide (recall 0.53), and the flexion estimate does not carry over
to new donor groups (about +18° on sit-to-stand). Details: [`knee-rehab-ml/docs/APP_MODEL.md`](knee-rehab-ml/docs/APP_MODEL.md).

## Reproduce

**Requirements:** Git, Python 3.12 or newer for the modelling scripts (tested with 3.13), Docker Desktop for the app
and the deployed-model build. No GPU. Results were produced on a Windows 11 laptop (16 CPU threads). Seeds are fixed
in the scripts. The dataset and the approved model files are committed, so nothing needs downloading.

```powershell
# 1. Modelling environment and tests
cd knee-rehab-ml
python -m venv .venv
.venv\Scripts\Activate.ps1                   # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt -e .
pytest -q                                    # 18 tests

# 2. Model study -> knee-rehab-ml/reports/synthetic_study/ (about 18 min on 16 threads; --workers 1: about 55 min)
python scripts\run_synthetic_study.py

# 3. Notebooks: run them top to bottom (seconds; they read the committed results and model release)
jupyter nbconvert --to notebook --execute --inplace notebooks\model_study.ipynb notebooks\model_walkthrough.ipynb

# 4. Deployed model (release, end-to-end test, demo set) -> knee-rehab-ml/reports/app_model/ (about 8 min)
cd ..
docker build --target production -t knee-demo:local deploy/knee-demo
docker run --rm --user 0 -v "${PWD}:/repo" -w /repo/knee-rehab-ml -e PYTHONPATH=/repo/deploy/knee-demo:/repo/knee-rehab-ml/src --entrypoint python knee-demo:local scripts/build_app_model.py
```

Step 4 must run in the app's runtime (Python 3.11.18, NumPy 2.4.4), because the app refuses a model built in any other
runtime. Without Docker, a Python 3.11.18 virtual environment with `pip install -r deploy/knee-demo/requirements.txt`
gives the same runtime; run the script there with `PYTHONPATH` set as in the Docker command. Add `--quick` for a
one-minute smoke build.

To recreate the exact committed model, add the build date and source commit that the committed release records:
`--release-date 20261125 --source-commit d036ca6174973f2a469c84e284be5ceb581a0044`. Both model files and all five
evidence files in `knee-rehab-ml/build/app_model/release/` then match `deploy/knee-demo/release/` byte for byte
(SHA-256 in `deploy/knee-demo/release/approval.json`). Without these options, the trees and every metric are the
same, but the file hashes differ because the release ID carries the build date. `approval.json` and `full-parity.json`
come from the verify and approve step in [`docs/model-handoff.md`](deploy/knee-demo/docs/model-handoff.md), not
from the build.

Figures and how to recreate each: [`knee-rehab-ml/reports/synthetic_study/FIGURES.md`](knee-rehab-ml/reports/synthetic_study/FIGURES.md).

- [`model_study.ipynb`](knee-rehab-ml/notebooks/model_study.ipynb) walks through the model study: data, every model
  against the baselines, tuning, the chosen models' test results, failures, the bias audit and the logic checks.
- [`model_walkthrough.ipynb`](knee-rehab-ml/notebooks/model_walkthrough.ipynb) loads the committed release with the
  app's own code, runs it on the sample recordings, checks the output matches the approved output, and charts the
  held-out test results.

### Web app

```powershell
cd deploy/knee-demo
.\scripts\setup.ps1                         # macOS: sh scripts/setup.sh
.\scripts\run.ps1 -Action Start             # macOS: sh scripts/run.sh start
```

Then open `https://localhost:8443`. The approved model release is committed in
[`deploy/knee-demo/release/`](deploy/knee-demo/release/), so analysis works straight after cloning. Create the demo
accounts as in the [app README](deploy/knee-demo/README.md#verify-and-sign-in), then upload one of the two simulated
recordings in `deploy/knee-demo/release/fixtures/` (`V23B10001.csv` healthy, `V23S10001.csv` severe). Do not use
`knee_demo/web/synthetic-example.csv` for this: it is a 4 Hz format example for the app's tests, and the real model
rejects it as `RECORDING_QUALITY_INVALID`. The full demo set (30 test recordings, answer key, expected results) comes
from step 4 above, in `knee-rehab-ml/build/app_model/demo/recordings/`. To install a rebuilt model, see
[`docs/model-handoff.md`](deploy/knee-demo/docs/model-handoff.md).

### Operations checks

```powershell
cd deploy/knee-demo
pip install -r requirements-test.txt -r ops/requirements-ops.txt
python ops/smoke_test.py --start-fixture          # sign in, upload, result, download
python -m pytest ops -q                            # drift check tests
```

The drift check runs in the app image against the approved release; `ops/drift_demo.py` builds four reports and a
clickable index (same population: Stable; simulated sensor wear, new donor group and simulated noisy sensor: Drift Detected)
and a simulated seven-week timeline of brace wear; the app shows them on its Drift scenarios tab.
Command and results: [`knee-rehab-ml/docs/APP_MODEL.md`](knee-rehab-ml/docs/APP_MODEL.md).

## Monitoring

- **Live:** `GET /v1/metrics` (physiotherapists only): request volume, p50/p95 latency, error rate, job queue and
  failures, model availability. Request logs record the route template and status, never IDs or file names.
- **Offline drift check:** `ops/drift_check.py` gives one verdict, Stable / Changing / Drift Detected, from six checks: each feature
  (PSI and KS), all features together (can a model tell old from new recordings?), the predicted exercise mix, the
  "uncertain" rate, sensor health (resistance creep) and rejected uploads. Significance comes from shuffling whole
  recordings. `ops/drift_demo.py` runs four demo scenarios (same population, sensor wear, new patient group, noisy
  sensor) and a simulated weekly timeline. Reports on real uploads appear on the app's Monitoring tab, simulated ones on its Drift scenarios tab. The reference must be data the model did not train on. Details and playbook:
  [`ops/README.md`](deploy/knee-demo/ops/README.md#4-drift-check-does-new-data-still-look-like-the-reference).

## Limitations

- All data are simulated (repetitions from the V2.3 generator; rest, ramps and a walking-like bout added between them).
  Results need confirming on real patients.
- The rep finder assumes a short still pause between repetitions.
- The flexion estimate needs per-person calibration to beat the per-exercise average on new people.

## Team

| Member | Main contribution |
|---|---|
| Christyasto Priyonggo Pambudi | Modelling analysis, leave-one-group-out evaluation, synthetic ablation and bias audit; repository ownership |
| Guan Zhenxie | Data collection and signal analysis; CI, smoke and load testing, model-approval lock, metrics endpoint, drift checks |
| Russell Goh | Project proposal and lecturer liaison; data-collection sessions; project coordination |
| Ti Kai Xin | Data collection; report synthesis, technical review, submission formatting, presentation |
| Zeng Xianbo Joseph | Synthetic dataset; model training and release; FastAPI web app and Docker deployment |

Full contribution statements are in the project report.

## Submission

- eDimension: upload the code, notebooks and the PDF report, without `DATA/` (the course asks for no dataset uploads).
  The dataset stays in this public repository at `DATA/Synthetic_Functional_v2_3/`.
- GitHub: this repository, public, with the PDF report in `Academic Report/`.
