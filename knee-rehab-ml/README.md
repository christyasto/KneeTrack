# knee-rehab-ml

Modelling for the knee-brace project (61.501 Production Ready ML, SUTD, 2026): our own NumPy models, the model
study that picks the best one, and the build of the model the web app deploys. Data: the simulated cohort
[`../DATA/Synthetic_Functional_v2_3/`](../DATA/Synthetic_Functional_v2_3/) (300 training sessions; held-out donor
groups P07 for validation and P08 for test).

## Contents

| Path | What |
|---|---|
| [`src/kneeml/scratch.py`](src/kneeml/scratch.py) | Our models and metrics in NumPy: decision tree (classification and multi-output regression), random forest, softmax regression, linear SVM, Gaussian naive Bayes, k-nearest neighbours, ridge, PCA, k-means, Gaussian mixture, unfamiliar-rep detector, within-session normalisation, bootstrap intervals, majority and mean baselines |
| [`src/kneeml/app_recordings.py`](src/kneeml/app_recordings.py) | Turns simulated sessions into full recordings in the app's upload format; regenerates the held-out sessions |
| [`scripts/run_synthetic_study.py`](scripts/run_synthetic_study.py) | **Model study**: 7 classifier families (exercise, severity) and 3 regressors (range of motion) against baselines, tuning, test once, figures |
| [`scripts/build_app_model.py`](scripts/build_app_model.py) | **Deployed model**: trains and exports the release the app runs, tests it end to end, writes the demo set |
| [`src/kneeml/live_window.py`](src/kneeml/live_window.py), [`scripts/run_live_window.py`](scripts/run_live_window.py) | **Live guess**: sliding-window exercise classifier for the Bluetooth stream (a guess every 0.1 s). The model: [`docs/LIVE_MODEL.md`](docs/LIVE_MODEL.md); wiring it to the brace and the web app: [`docs/LIVE_DEMO_SETUP.md`](docs/LIVE_DEMO_SETUP.md) |
| [`src/kneeml/live_both.py`](src/kneeml/live_both.py), [`scripts/run_live_real.py`](scripts/run_live_real.py) | **Demo model**: one guess for both knees from all 6 sensors, trained on real brace recordings and personalised to the presenter for the live demo (a proof of concept that the chain works in real time; accuracy on new people is reported separately): [`docs/LIVE_REAL_MODEL.md`](docs/LIVE_REAL_MODEL.md) |
| [`notebooks/`](notebooks/) | `model_study.ipynb`: the model study step by step (data, models against baselines, tuning, test, failures, bias audit). `model_walkthrough.ipynb`: the deployed release run through the app's own code |
| [`tests/`](tests/) | Every model against its scikit-learn twin; stitched recordings through the app's own parser |
| [`reports/synthetic_study/`](reports/synthetic_study/) | Model-study tables and figures ([`FIGURES.md`](reports/synthetic_study/FIGURES.md) says how to recreate each) |
| [`reports/app_model/`](reports/app_model/) | Deployed-model results ([`docs/APP_MODEL.md`](docs/APP_MODEL.md): method, choices, limits, drift checks) |
| [`docs/MODELS.md`](docs/MODELS.md) | Model by model: what each one does, the features it sees, the code, the settings searched and its scores |

## Run

```powershell
cd knee-rehab-ml
python -m venv .venv
.venv\Scripts\Activate.ps1                 # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt -e .
pytest -q                                  # 22 tests, about 10 s (the app-parser test needs the app's packages)
python scripts\run_synthetic_study.py      # -> reports\synthetic_study\ (about 18 min on 16 CPU threads)
python scripts\run_synthetic_study.py --workers 1   # same numbers in one process (about 55 min)
python scripts\run_live_window.py          # -> reports\live_window\ and build\live_window\ (about 4 min)
python scripts\run_live_real.py            # -> reports\live_real\ and build\live_real\ (about 5 min; needs the git-ignored recordings)
jupyter nbconvert --to notebook --execute --inplace notebooks\model_study.ipynb notebooks\model_walkthrough.ipynb
```

The notebooks read the committed results (`reports/`) and model release, so they run in seconds without the
study or the build. To open them interactively, use VS Code or `pip install jupyterlab`.

The deployed model must be built in the app's runtime (Python 3.11.18, NumPy 2.4.4), so it runs in the app's Docker
image. From the repository root:

```powershell
docker build --target production -t knee-demo:local deploy/knee-demo
docker run --rm --user 0 -v "${PWD}:/repo" -w /repo/knee-rehab-ml -e PYTHONPATH=/repo/deploy/knee-demo:/repo/knee-rehab-ml/src --entrypoint python knee-demo:local scripts/build_app_model.py
```

About 8 minutes; `--quick` gives a smoke build in under a minute. Without Docker, a Python 3.11.18 environment with
`pip install -r ../deploy/knee-demo/requirements.txt` gives the same runtime. Outputs in `build/app_model/` (not committed):
`release/` (model files and evidence), `demo/` (presentation set and drift-check folders), `recordings/`.
Add `--release-date 20261125 --source-commit d036ca6174973f2a469c84e284be5ceb581a0044` to rebuild the committed
release byte for byte (these are the build date and commit it records; see the top-level README).

## Model study (`reports/synthetic_study/`)

Repetitions cut in advance; 300 simulated training sessions (8,976 reps); validation 900 reps, test 930 reps. Every
setting is tuned on the mean over 7 held-out groups (6 leave-one-donor-group-out folds plus validation); the model
is chosen on that score and tested once. Brackets: 95% interval from resampling whole test sessions.

| Task | Chosen model | Test | Baseline(s) |
|---|---|---|---|
| Exercise (3 classes), macro-F1 | Random forest, session-normalised features | **0.87** [0.85-0.89] | majority 0.18; duration only 0.52 |
| Severity, heel slide, macro-F1 | Random forest, raw features | **0.74** [0.65-0.80] | majority 0.25; duration only 0.67 |
| Severity, seated knee extension, macro-F1 | Softmax regression, raw features | **0.62** [0.50-0.71] | majority 0.25; duration only **0.67** |
| Range of motion, MAE (6 held-out groups) | Ridge regression | **9.2°** | mean per exercise 13.7° |

- **Session normalisation** (each feature scaled within its own session) removes each session's sensor offset and
  lifts exercise recognition from 0.65 to 0.76 tuning macro-F1. It hurts severity, which depends on the whole
  session being slower, so severity uses raw features.
- **Logic checks** (`logic_checks.csv`): slower reps and smaller range with more severity, in the data and in the
  predictions; 21 checks, 20 OK, 1 flagged (the unfamiliar-rep detector does not treat an unseen sit-to-stand as unusual).
- For seated knee extension the sensors add little over rep duration; "moderate" is the hardest class.
- **Unfamiliar-rep detector** (Gaussian mixture): flags 4% of normal test reps and 38% of reps with a simulated
  loose brace; the exercise model is right on 6% of flagged reps against 81% of the rest.
- Per-class precision and recall, subgroups (bias audit), failures, learning and loss curves: see the CSV and PNG
  files and [`FIGURES.md`](reports/synthetic_study/FIGURES.md).

## Deployed model (`reports/app_model/`)

The app gets whole recordings and finds the repetitions itself, so the deployed model is trained and tested that
way: simulated sessions are stitched into full recordings, and the app's own code finds the reps and computes the
features. Test on 30 held-out simulated recordings, used once:

| What | Result | Baseline |
|---|---|---|
| True reps found by the app's rep finder | 96.5% | - |
| Exercise or no exercise (4 classes), macro-F1 on answered segments (91% answered) | **0.84** (accuracy 0.93) | majority 0.19 |
| Peak flexion MAE, healthy sessions | 14.9° | **10.7°** (average for the exercise) |

Sit-to-stand is the weak class (recall 0.53), and the flexion estimate does not carry over to new donor groups.
Full method, choices, limits and drift checks: [`docs/APP_MODEL.md`](docs/APP_MODEL.md).

## Live guess (`reports/live_window/`)

The deployed model labels a rep about 2 s after it ends. For a screen that reacts while the patient moves, a second
model looks at the last 2 s of one knee's signal every 0.1 s (27 causal features, our random forest) and guesses the
exercise or "none". Same stitched recordings and splits; tuned on P07, tested once on P08 (74,012 live guesses):

| What | Result | Baseline |
|---|---|---|
| Macro-F1 per guess (4 classes) | **0.74** [0.73-0.75] (validation 0.82) | majority 0.20; movement rule 0.28; softmax 0.58 |
| Reps whose right label appears and holds before the rep ends | 89%, median 0.1 s after the rep starts | rep-level model: about 2 s after it ends |

Sit-to-stand is again the weak class (recall 0.47). Method, choices and limits:
[`docs/LIVE_MODEL.md`](docs/LIVE_MODEL.md). Brace to browser to server, step by step:
[`docs/LIVE_DEMO_SETUP.md`](docs/LIVE_DEMO_SETUP.md).
