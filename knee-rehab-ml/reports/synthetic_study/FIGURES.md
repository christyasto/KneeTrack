# Figures: synthetic-cohort model study

All figures are produced by one command, from the `knee-rehab-ml` folder:

    python scripts/run_synthetic_study.py

Data: `DATA/Synthetic_Functional_v2_3` (simulated sessions). Seeds fixed (`RANDOM_STATE = 0`).

| File | What it shows |
|---|---|
| `fig_exercise_model_comparison.png` | Tuning macro-F1 (mean and SD over 7 held-out groups) and test macro-F1 of every model family. The selected model is marked |
| `fig_exercise_confusion.png` | Test confusion matrix of the selected exercise model (counts and row percentages) |
| `fig_exercise_feature_importance.png` | Permutation importance on validation: macro-F1 lost when one feature is shuffled (random forest only) |
| `fig_rom_predicted_vs_true.png` | Range of motion: pooled held-out-group predictions of the best regressor against the simulated value |
| `fig_loss_curves.png` | Training loss at every gradient step of our softmax regression and linear SVM (session-normalised features) |
| `fig_learning_curve.png` | Exercise macro-F1 against the number of simulated training sessions (mean and SD over 5 random subsets; softmax) |
| `fig_unfamiliar_reps.png` | Share of reps the Gaussian-mixture detector flags as unfamiliar: normal held-out reps, simulated sensor drift, a loose brace and a movement it never saw |

Tables: `exercise_results.csv` and `severity_results.csv` list every model on both feature sets (raw, and
session-normalised) with test macro-F1 and a 95% confidence interval (500 bootstrap resamples of whole test
sessions). `logic_checks.csv` lists the common-sense checks (slower and smaller range with more severity, in the
data and in the predictions); every FLAG needs an explanation in the report.

The same results are shown step by step, with the tables and plots recreated from these CSV files, in
[`notebooks/model_study.ipynb`](../../notebooks/model_study.ipynb). Its last section retrains the chosen exercise
model and checks that it reproduces the committed test macro-F1 exactly.
