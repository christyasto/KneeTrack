"""Model study on the simulated V2.3 cohort with our own NumPy models (scikit-learn only as a check).

    python scripts/run_synthetic_study.py              # about 18 min on 16 CPU threads; no GPU needed
    python scripts/run_synthetic_study.py --workers 1  # same numbers in one process (about 55 min)

Dataset: DATA/Synthetic_Functional_v2_3 (simulated sessions; see its README). V2.3 = V2.2 (baseline,
moderate and severe sessions from different donors) with healthy rep timing matched to the recorded speed.
Each simulated repetition has the same 22 textile features the app computes.

    split        source                                                       rows
    train        300 simulated sessions (combined/exercise_all_scenarios_…)  8,976 repetitions
    validation   evaluation/heldout_synthetic_features.csv, split=validation    900 repetitions
    test         evaluation/heldout_synthetic_features.csv, split=test          930 repetitions

The validation and test rows come from donor recordings that never enter training (the package keeps
them apart: "never merge into the training cohort"), so a model cannot score well by memorising.

Tuning uses SEVEN held-out groups, not one: the training cohort comes from six donor groups, so every
setting is scored by training without one group at a time (6 rounds) plus once on the validation set,
and the 7 macro-F1 scores are averaged. A single held-out group is too noisy to pick a winner (a first
run that tuned on validation alone picked a random forest that fell from 0.74 to 0.56 on test).
The test set is used once, at the end.

Three tasks:
  A. Exercise recognition (heel slide / seated knee extension / sit-to-stand): seven model families,
     each tuned on the 7 held-out groups, then tested once. The best family on that tuning score is the
     selected model.
  B. Severity (baseline / moderate / severe) per exercise, with the same split.
  C. Range of motion in degrees (regression): leave-one-donor-group-out over the training cohort,
     because the held-out files carry no angle targets.

Every tuned model is refitted with the identical settings in scikit-learn and both test scores are listed.

Outputs (reports/synthetic_study/): CSV tables and PNG figures; each figure's caption, with the command
that recreates it, is in reports/synthetic_study/FIGURES.md. Seeds are fixed (RANDOM_STATE).
"""
import argparse
import itertools
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.decomposition import PCA as SkPCA  # noqa: E402
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import f1_score, mean_absolute_error, root_mean_squared_error  # noqa: E402
from sklearn.naive_bayes import GaussianNB  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import LinearSVC  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402

from kneeml import scratch  # noqa: E402

# The scikit-learn LinearSVC twin is only a check; liblinear's convergence warning is noise here.
warnings.filterwarnings("ignore", message="Liblinear failed to converge")

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT.parent / "DATA" / "Synthetic_Functional_v2_3"
RANDOM_STATE = 0
# Parallel workers: about 85% of the logical CPU cores by default (--workers to change; 1 = no parallelism).
# Every job is seeded and results are collected in a fixed order, so the numbers do not depend on this.
WORKERS = max(1, int((os.cpu_count() or 1) * 0.85))
FEATURES = [f"{c}_{s}" for c in ["lateral", "central", "medial"]
            for s in ["std", "p10", "p90", "range", "mean_abs_slope", "end_minus_start"]]
FEATURES += ["corr_lateral_central", "corr_lateral_medial", "corr_central_medial", "duration_s"]
FEATURE_SETS = ["raw", "session-normalised"]
EXERCISES = ["heel_slide", "seated_knee_extension", "sit_to_stand"]
SEVERITY = ["baseline", "moderate", "severe"]
DURATION = [FEATURES.index("duration_s")]


# ----------------------------------------------------------------------------- model families

def families(n_classes):
    """name -> (our model factory, parameter grid, sklearn twin factory, which feature columns)."""
    rs = RANDOM_STATE
    return {
        "majority (baseline)": (lambda: scratch.MajorityClass(), {}, None, None),
        "duration only (baseline)": (lambda max_depth: scratch.DecisionTree(max_depth=max_depth),
                                     {"max_depth": [1, 2, 3, 4]},
                                     lambda max_depth: DecisionTreeClassifier(max_depth=max_depth, random_state=rs), DURATION),
        "softmax regression": (lambda l2: scratch.SoftmaxRegression(l2=l2),
                               {"l2": [1e-4, 1e-3, 1e-2, 1e-1]},
                               None, None),  # twin needs n: built in sklearn_twin()
        "linear SVM (hinge loss)": (lambda l2: scratch.LinearSVM(l2=l2),
                                    {"l2": [1e-3, 1e-2, 1e-1]},
                                    None, None),  # twin needs n: built in sklearn_twin()
        "naive Bayes": (lambda: scratch.GaussianNaiveBayes(), {}, lambda: GaussianNB(), None),
        "PCA + naive Bayes": (lambda n_components: scratch.WithPCA(scratch.GaussianNaiveBayes(), n_components=n_components),
                              {"n_components": [0.90, 0.95, 0.99]},
                              lambda n_components: make_pipeline(StandardScaler(), SkPCA(n_components=n_components), GaussianNB()), None),
        "k-nearest neighbours": (lambda k: scratch.KNearestNeighbours(k=k), {"k": [1, 5, 15, 31]},
                                 lambda k: make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k)), None),
        "decision tree": (lambda max_depth, min_samples_leaf: scratch.DecisionTree(max_depth=max_depth, min_samples_leaf=min_samples_leaf),
                          {"max_depth": [3, 5, 8, 12, None], "min_samples_leaf": [1, 5, 20]},
                          lambda max_depth, min_samples_leaf: DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=min_samples_leaf, random_state=rs), None),
        "random forest": (lambda max_depth, min_samples_leaf, max_features: scratch.RandomForest(
                              n_estimators=100, max_depth=max_depth, min_samples_leaf=min_samples_leaf, max_features=max_features, random_state=rs),
                          {"max_depth": [None], "min_samples_leaf": [1, 5], "max_features": ["sqrt", 0.5]},
                          lambda max_depth, min_samples_leaf, max_features: RandomForestClassifier(
                              n_estimators=100, max_depth=max_depth, min_samples_leaf=min_samples_leaf, max_features=max_features, random_state=rs), None),
    }


def grid(params):
    keys = list(params)
    return [dict(zip(keys, values)) for values in itertools.product(*params.values())] or [{}]


def sklearn_twin(name, family, params, n_train):
    if name == "softmax regression":   # same mean-loss L2 penalty: C = 1 / (n * l2)
        return make_pipeline(StandardScaler(), LogisticRegression(C=1 / (n_train * params["l2"]), max_iter=5000))
    if name == "linear SVM (hinge loss)":  # same objective: C = 1 / (n * l2)
        return make_pipeline(StandardScaler(), LinearSVC(C=1 / (n_train * params["l2"]), loss="hinge", dual=True,
                                                         max_iter=20000, intercept_scaling=100, random_state=RANDOM_STATE))
    return family[2](**params) if family[2] else None


def tuning_folds(Xtr, ytr, groups, Xva, yva):
    """Six leave-one-donor-group-out folds inside the training cohort, plus the validation set."""
    folds = [(groups != g, groups == g, f"without {g}") for g in sorted(set(groups))]
    return [(Xtr[a], ytr[a], Xtr[b], ytr[b], name) for a, b, name in folds] + [(Xtr, ytr, Xva, yva, "validation")]


# ----------------------------------------------------------------------------- parallel helpers

_SHARED = {}


def _init_worker(shared):
    """Runs once in every worker process: keep the task's arrays, so jobs only send small descriptions."""
    _SHARED.clear()
    _SHARED.update(shared)


def run_jobs(function, jobs, shared):
    """function(job) for every job, in parallel worker processes; results come back in the order of `jobs`."""
    if WORKERS <= 1 or len(jobs) <= 1:
        _init_worker(shared)
        return [function(job) for job in jobs]
    for var in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:   # one thread per worker
        os.environ.setdefault(var, "1")
    with ProcessPoolExecutor(max_workers=min(WORKERS, len(jobs)), initializer=_init_worker, initargs=(shared,)) as pool:
        return list(pool.map(function, jobs))


def _tuning_job(job):
    """One model setting scored on one of the 7 held-out groups."""
    name, params, fold_index = job
    d = _SHARED
    family = families(len(d["labels"]))[name]
    cols = family[3] or slice(None)
    Xa, ya, Xb, yb, _ = tuning_folds(d["Xtr"], d["ytr"], d["groups"], d["Xva"], d["yva"])[fold_index]
    started = time.time()
    score = scratch.macro_f1(yb, family[0](**params).fit(Xa[:, cols], ya).predict(Xb[:, cols]), d["labels"])
    return score, time.time() - started


def _final_job(job):
    """The chosen setting refitted on the whole training cohort, tested once, plus its scikit-learn twin."""
    name, params = job
    d = _SHARED
    labels, yte, test_groups = d["labels"], d["yte"], d["test_groups"]
    family = families(len(labels))[name]
    cols = family[3] or slice(None)
    model = family[0](**params).fit(d["Xtr"][:, cols], d["ytr"])
    pred = model.predict(d["Xte"][:, cols])
    test = scratch.classification_report(yte, pred, labels)
    low, high = (scratch.bootstrap_interval(yte, pred, test_groups, lambda t, p: scratch.macro_f1(t, p, labels),
                                            n_boot=500, random_state=RANDOM_STATE)
                 if test_groups is not None else (np.nan, np.nan))
    twin = sklearn_twin(name, family, params, len(d["ytr"]))
    twin_f1 = (f1_score(yte, twin.fit(d["Xtr"][:, cols], d["ytr"]).predict(d["Xte"][:, cols]), labels=labels, average="macro")
               if twin is not None else np.nan)
    return model, cols, test, low, high, twin_f1


def tune_and_test(Xtr, ytr, groups, Xva, yva, Xte, yte, labels, task, out, log, test_groups=None, features="raw"):
    """Tune every family on the mean macro-F1 over 7 held-out groups, refit the best setting on the whole
    training cohort, test each family once. Returns tables. The fits run in parallel (run_jobs)."""
    tuning, results, fitted = [], [], {}
    shared = {"Xtr": Xtr, "ytr": ytr, "groups": groups, "Xva": Xva, "yva": yva, "Xte": Xte, "yte": yte,
              "labels": labels, "test_groups": test_groups}
    n_folds = len(tuning_folds(Xtr, ytr, groups, Xva, yva))
    settings = [(name, params) for name, family in families(len(labels)).items() for params in grid(family[1])]
    scored = iter(run_jobs(_tuning_job, [(n, p, f) for n, p in settings for f in range(n_folds)], shared))
    best_of = {}
    for name, params in settings:
        runs = [next(scored) for _ in range(n_folds)]
        scores = [r[0] for r in runs]
        tuning.append({"task": task, "features": features, "model": name, "params": json.dumps(params),
                       "tuning_macro_f1_mean": float(np.mean(scores)), "tuning_macro_f1_std": float(np.std(scores)),
                       "validation_macro_f1": scores[-1], "fit_seconds": round(sum(r[1] for r in runs), 2)})
        best = best_of.get(name)
        if best is None or np.mean(scores) > best[0] + 1e-12:
            best_of[name] = (float(np.mean(scores)), params, scores)
    names = list(best_of)
    finals = run_jobs(_final_job, [(n, best_of[n][1]) for n in names], shared)
    for name, (model, cols, test, low, high, twin_f1) in zip(names, finals):
        score, params, scores = best_of[name]
        results.append({"task": task, "features": features, "model": name, "best_params": json.dumps(params), "tuning_macro_f1": score,
                        "tuning_macro_f1_std": float(np.std(scores)), "validation_macro_f1": scores[-1],
                        "test_accuracy": test["accuracy"], "test_macro_precision": test["macro_precision"],
                        "test_macro_recall": test["macro_recall"], "test_macro_f1": test["macro_f1"],
                        "test_macro_f1_ci_low": low, "test_macro_f1_ci_high": high,
                        "sklearn_twin_test_macro_f1": twin_f1})
        fitted[name] = (model, cols)
        log(f"  {name:26s} tuning F1 {score:.3f} (sd {np.std(scores):.3f})  test F1 {test['macro_f1']:.3f} "
            f"[95% CI {low:.2f}-{high:.2f}]  "
            f"sklearn {twin_f1:.3f}  {params}")
    results = pd.DataFrame(results)
    selected = results.loc[results.tuning_macro_f1.idxmax(), "model"]
    results["selected"] = results.model == selected
    return pd.DataFrame(tuning), results, fitted, selected


# ----------------------------------------------------------------------------- figures

def plot_comparison(results, title, path):
    fig, ax = plt.subplots(figsize=(8.5, 1.2 + 0.33 * len(results)))
    y = np.arange(len(results))
    ax.barh(y - 0.2, results.tuning_macro_f1, 0.4, xerr=results.tuning_macro_f1_std, label="tuning (mean of 7 held-out groups)",
            color="#8fb3d9", error_kw={"lw": 1})
    ax.barh(y + 0.2, results.test_macro_f1, 0.4, label="test", color="#1f5fa8")
    tag = results.features.map({"raw": "raw", "session-normalised": "normalised"}) if "features" in results else ""
    ax.set_yticks(y, [f"{m} [{t}]" + ("  (selected)" if s else "") for m, t, s in zip(results.model, tag, results.selected)])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("macro-F1")
    ax.set_title(f"{title}\n[raw] = features as computed; [normalised] = scaled within each session", fontsize=10)
    ax.legend(loc="upper right")   # the top rows are the weak baselines, so this corner is empty
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_confusion(matrix, labels, title, path):
    fig, ax = plt.subplots(figsize=(5, 4.4))
    share = matrix / matrix.sum(axis=1, keepdims=True)
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i, j in itertools.product(range(len(labels)), repeat=2):
        ax.text(j, i, f"{matrix[i, j]}\n{share[i, j]:.0%}", ha="center", va="center",
                color="white" if share[i, j] > 0.6 else "black", fontsize=9)
    short = [label.replace("seated_knee_extension", "knee ext.").replace("_", " ") for label in labels]
    ax.set_xticks(range(len(labels)), short)
    ax.set_yticks(range(len(labels)), short)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_importance(names, drops, path):
    order = np.argsort(drops)[::-1][:12]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh(range(len(order)), drops[order], color="#1f5fa8")
    ax.set_yticks(range(len(order)), [names[i] for i in order])
    ax.invert_yaxis()
    ax.set_xlabel("drop in validation macro-F1 when the feature is shuffled")
    ax.set_title("Exercise model: most important features (permutation)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_regression(true, pred, exercise, path):
    fig, ax = plt.subplots(figsize=(5.2, 5))
    for name, colour in zip(EXERCISES, ["#1f5fa8", "#d9822b", "#3a9a5b"]):
        m = exercise == name
        ax.scatter(true[m], pred[m], s=6, alpha=0.35, color=colour, label=name.replace("_", " "))
    lims = [min(true.min(), pred.min()), max(true.max(), pred.max())]
    ax.plot(lims, lims, "k--", lw=1)
    ax.set_xlabel("simulated range of motion (deg)")
    ax.set_ylabel("predicted (deg)")
    ax.set_title("Range of motion: held-out donor groups")
    ax.legend(markerscale=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------- tasks

def feature_matrix(frame, feature_set):
    """raw = the 22 features as computed; session-normalised = each feature z-scored within its session."""
    X = frame[FEATURES].to_numpy()
    return X if feature_set == "raw" else scratch.normalise_within_session(X, frame.session_id.to_numpy())


def task_exercise(train, val, test, out, log):
    tunings, all_results, fitted_by_set = [], [], {}
    for feature_set in FEATURE_SETS:
        log(f"A. Exercise recognition, {feature_set} features")
        Xtr, ytr = feature_matrix(train, feature_set), train.exercise.to_numpy()
        Xva, yva = feature_matrix(val, feature_set), val.exercise.to_numpy()
        Xte, yte = feature_matrix(test, feature_set), test.exercise.to_numpy()
        tuning, results, fitted, _ = tune_and_test(Xtr, ytr, train.donor_person_id.to_numpy(), Xva, yva, Xte, yte,
                                                   EXERCISES, "exercise", out, log, test.session_id.to_numpy(), feature_set)
        tunings.append(tuning)
        all_results.append(results)
        fitted_by_set[feature_set] = fitted
    tuning, results = pd.concat(tunings), pd.concat(all_results, ignore_index=True)
    best = results.loc[results.tuning_macro_f1.idxmax()]       # chosen on tuning score only, never on test
    selected, feature_set = best.model, best.features
    results["selected"] = (results.model == selected) & (results.features == feature_set)
    Xva, yva = feature_matrix(val, feature_set), val.exercise.to_numpy()
    Xte, yte = feature_matrix(test, feature_set), test.exercise.to_numpy()
    log(f"  selected: {selected} on {feature_set} features")
    model, cols = fitted_by_set[feature_set][selected]
    pred = model.predict(Xte[:, cols])
    report = scratch.classification_report(yte, pred, EXERCISES)
    per_class = pd.DataFrame([{"class": c, "precision": report[f"{c}_precision"], "recall": report[f"{c}_recall"],
                               "f1": report[f"{c}_f1"], "support": int((yte == c).sum())} for c in EXERCISES])
    per_class.to_csv(out / "exercise_test_per_class.csv", index=False)
    matrix = scratch.confusion_matrix(yte, pred, EXERCISES)
    plot_confusion(matrix, EXERCISES, f"Exercise, test set: {selected}\n({feature_set} features)", out / "fig_exercise_confusion.png")
    plot_comparison(results, "Exercise recognition: model comparison", out / "fig_exercise_model_comparison.png")
    # Subgroups: does the model work equally across simulated severity levels and both legs?
    groups = []
    for column in ["scenario_label", "side"]:
        for value in sorted(test[column].unique()):
            m = (test[column] == value).to_numpy()
            r = scratch.classification_report(yte[m], pred[m], EXERCISES)
            groups.append({"group": column, "value": value, "n": int(m.sum()), "accuracy": r["accuracy"], "macro_f1": r["macro_f1"]})
    pd.DataFrame(groups).to_csv(out / "exercise_test_subgroups.csv", index=False)
    # Failure examples: the most confident wrong predictions.
    proba = (model.predict_proba(Xte[:, cols]) if hasattr(model, "predict_proba")
             else scratch.SoftmaxRegression._softmax(model.decision_function(Xte[:, cols])))
    wrong = np.flatnonzero(pred != yte)
    worst = wrong[np.argsort(-proba[wrong].max(axis=1))][:15]
    test.iloc[worst][["session_id", "rep_id", "side", "scenario_label", "exercise", "duration_s"]].assign(
        predicted=pred[worst], confidence=proba[worst].max(axis=1)).to_csv(out / "exercise_test_failures.csv", index=False)
    if isinstance(model, scratch.RandomForest):
        drops = model.feature_importances(Xva, yva, lambda t, p: scratch.macro_f1(t, p, EXERCISES), random_state=RANDOM_STATE)
        pd.DataFrame({"feature": FEATURES, "macro_f1_drop": drops}).sort_values("macro_f1_drop", ascending=False).to_csv(
            out / "exercise_feature_importance.csv", index=False)
        plot_importance(FEATURES, drops, out / "fig_exercise_feature_importance.png")
    return tuning, results, report, f"{selected} ({feature_set} features)"


def task_severity(train_all, val, test, out, log, severity_models):
    rows_tuning, rows_results = [], []
    for exercise in ["heel_slide", "seated_knee_extension"]:
        log(f"B. Severity, {exercise}")
        # The target is the per-rep label (movement_label): in a moderate or severe session often only one leg
        # is affected, and the other leg's reps are normal movements labelled baseline.
        # Normalisation uses the whole session (all exercises), then keeps this exercise's eligible reps.
        for feature_set in FEATURE_SETS:
            tr_all, va_all, te_all = (feature_matrix(train_all, feature_set), feature_matrix(val, feature_set),
                                      feature_matrix(test, feature_set))
            tr_mask = ((train_all.exercise == exercise) & (train_all.severity_eligible == 1)).to_numpy()
            va_mask = ((val.exercise == exercise) & (val.severity_eligible == 1)).to_numpy()
            te_mask = ((test.exercise == exercise) & (test.severity_eligible == 1)).to_numpy()
            log(f"  [{feature_set} features]")
            tuning, results, fitted, _ = tune_and_test(
                tr_all[tr_mask], train_all.movement_label.to_numpy()[tr_mask], train_all.donor_person_id.to_numpy()[tr_mask],
                va_all[va_mask], val.movement_label.to_numpy()[va_mask],
                te_all[te_mask], test.movement_label.to_numpy()[te_mask],
                SEVERITY, f"severity_{exercise}", out, log, test.session_id.to_numpy()[te_mask], feature_set)
            rows_tuning.append(tuning)
            rows_results.append(results)
            if feature_set == "raw":
                severity_models[exercise] = (fitted, te_all[te_mask], test[te_mask])
    return pd.concat(rows_tuning), pd.concat(rows_results)


def task_range_of_motion(train, out, log):
    """Leave-one-donor-group-out: the 300 training sessions come from 6 donor groups; each fold holds one
    group out entirely. Hyperparameters are chosen inside each fold on one further held-out group."""
    log("C. Range of motion (regression)")
    exercise_code = {name: i for i, name in enumerate(EXERCISES)}
    X = np.column_stack([train[FEATURES].to_numpy(), train.exercise.map(exercise_code).to_numpy()])
    onehot = np.eye(len(EXERCISES))[X[:, -1].astype(int)]
    X_model = np.column_stack([X[:, :-1], onehot])   # exercise is known (or predicted by task A)
    y = train.simulated_rom_deg.to_numpy()
    groups = train.donor_person_id.to_numpy()
    names = sorted(set(groups))
    rows_per_fold = run_jobs(_rom_fold, list(range(len(names))), {"X": X, "X_model": X_model, "y": y, "groups": groups})
    folds, pooled = [], {name: np.full(len(y), np.nan) for name in rom_candidates(X.shape[1])}
    for held, (rows, preds) in zip(names, rows_per_fold):
        folds.extend(rows)
        for name, pred in preds.items():
            pooled[name][groups == held] = pred
        log(f"  held-out group {held}: " + ", ".join(f"{f['model'].replace(' (baseline)', '')} {f['mae']:.1f}" for f in rows))
    folds = pd.DataFrame(folds)
    summary = folds.groupby("model", sort=False).agg(mae_mean=("mae", "mean"), mae_std=("mae", "std"),
                                                     rmse_mean=("rmse", "mean"), rmse_std=("rmse", "std")).reset_index()
    best_model = summary[~summary.model.str.contains("sklearn")].sort_values("mae_mean").iloc[0].model
    plot_regression(y, pooled[best_model], train.exercise.to_numpy(), out / "fig_rom_predicted_vs_true.png")
    return folds, summary, best_model, pooled[best_model]


def rom_candidates(n_columns):
    return {
        "mean per exercise (baseline)": (lambda: scratch.MeanByGroup(group_column=n_columns - 1), [{}], "group"),
        "ridge regression": (lambda alpha: scratch.RidgeRegression(alpha=alpha), grid({"alpha": [0.1, 1, 10, 100]}), "model"),
        "decision tree": (lambda max_depth: scratch.DecisionTree(task="regression", max_depth=max_depth, min_samples_leaf=5),
                          grid({"max_depth": [4, 8, 12]}), "model"),
        "random forest": (lambda min_samples_leaf: scratch.RandomForest(task="regression", n_estimators=60, max_features=0.5,
                                                                         min_samples_leaf=min_samples_leaf, random_state=RANDOM_STATE),
                          grid({"min_samples_leaf": [2, 10]}), "model"),
    }


def _rom_fold(i):
    """One held-out donor group: tune each regressor on a further group, refit, predict the held-out group."""
    X, X_model, y, groups = _SHARED["X"], _SHARED["X_model"], _SHARED["y"], _SHARED["groups"]
    names = sorted(set(groups))
    held, inner = names[i], names[(i + 1) % len(names)]
    outer_train, test_mask = groups != held, groups == held
    fit_mask, tune_mask = outer_train & (groups != inner), groups == inner
    rows, preds = [], {}
    for name, (factory, params_list, kind) in rom_candidates(X.shape[1]).items():
        data = X if kind == "group" else X_model
        best = min(params_list, key=lambda p: scratch.regression_report(
            y[tune_mask], factory(**p).fit(data[fit_mask], y[fit_mask]).predict(data[tune_mask]))["mae"])
        model = factory(**best).fit(data[outer_train], y[outer_train])
        preds[name] = pred = model.predict(data[test_mask])
        r = scratch.regression_report(y[test_mask], pred)
        rows.append({"model": name, "held_out_group": held, "params": json.dumps(best), "mae": r["mae"], "rmse": r["rmse"]})
    # scikit-learn twin of the forest with this fold's chosen setting
    chosen = json.loads(rows[-1]["params"])
    twin = RandomForestRegressor(n_estimators=60, max_features=0.5, random_state=RANDOM_STATE, **chosen)
    pred = twin.fit(X_model[outer_train], y[outer_train]).predict(X_model[test_mask])
    rows.append({"model": "random forest (sklearn twin)", "held_out_group": held, "params": json.dumps(chosen),
                 "mae": mean_absolute_error(y[test_mask], pred), "rmse": root_mean_squared_error(y[test_mask], pred)})
    return rows, preds


# ----------------------------------------------------------------------------- E. training behaviour

def task_training_curves(train, val, test, out, log):
    """Loss curves of our gradient-descent models, and a learning curve (score against training-set size).

    Both use softmax regression / the linear SVM on session-normalised features: they are fast enough to refit
    many times and close to the best model, so the curves describe the realistic setting."""
    log("E. Loss curves and learning curve")
    Xtr = feature_matrix(train, "session-normalised")
    soft = scratch.SoftmaxRegression(l2=1e-3).fit(Xtr, train.exercise)
    svm = scratch.LinearSVM(l2=1e-2).fit(Xtr, train.exercise)
    log(f"  softmax: {soft.n_iter_} steps, loss {soft.loss_history_[0]:.3f} -> {soft.loss_history_[-1]:.3f}; "
        f"linear SVM: {svm.epochs} steps, objective {svm.loss_history_[0]:.3f} -> {min(svm.loss_history_):.3f}")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    axes[0].plot(soft.loss_history_, color="#1f5fa8")
    axes[0].set_title("Softmax regression: cross-entropy + L2")
    axes[1].plot(svm.loss_history_, color="#d9822b")
    axes[1].set_title("Linear SVM: hinge loss + L2 (3 one-vs-rest)")
    for ax in axes:
        ax.set_xlabel("gradient step")
        ax.set_ylabel("training loss")
        ax.set_xscale("log")
    fig.tight_layout()
    fig.savefig(out / "fig_loss_curves.png", dpi=130)
    plt.close(fig)

    rng = np.random.default_rng(RANDOM_STATE)
    sessions = train.session_id.unique()
    Xva, Xte = feature_matrix(val, "session-normalised"), feature_matrix(test, "session-normalised")
    rows = []
    for n in [15, 30, 60, 120, 200, len(sessions)]:
        for repeat in range(1 if n == len(sessions) else 5):
            pick = rng.choice(sessions, n, replace=False)
            m = train.session_id.isin(pick).to_numpy()
            model = scratch.SoftmaxRegression(l2=1e-3).fit(Xtr[m], train.exercise.to_numpy()[m])
            rows.append({"sessions": n, "repeat": repeat,
                         "train_macro_f1": scratch.macro_f1(train.exercise.to_numpy()[m], model.predict(Xtr[m]), EXERCISES),
                         "validation_macro_f1": scratch.macro_f1(val.exercise.to_numpy(), model.predict(Xva), EXERCISES),
                         "test_macro_f1": scratch.macro_f1(test.exercise.to_numpy(), model.predict(Xte), EXERCISES)})
    curve = pd.DataFrame(rows)
    summary = curve.groupby("sessions").agg(["mean", "std"]).drop(columns="repeat")
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary = summary.reset_index()
    for r in summary.itertuples():
        log(f"  {r.sessions:3d} sessions: train {r.train_macro_f1_mean:.3f}  validation {r.validation_macro_f1_mean:.3f}  "
            f"test {r.test_macro_f1_mean:.3f}")
    fig, ax = plt.subplots(figsize=(6, 4))
    for col, colour, label in [("train", "#8fb3d9", "training sessions"), ("validation", "#d9822b", "validation"),
                               ("test", "#1f5fa8", "test")]:
        mean, sd = summary[f"{col}_macro_f1_mean"], summary[f"{col}_macro_f1_std"].fillna(0)
        ax.plot(summary.sessions, mean, "o-", color=colour, label=label)
        ax.fill_between(summary.sessions, mean - sd, mean + sd, color=colour, alpha=0.2)
    ax.set_xscale("log")
    ax.set_xticks(summary.sessions, [str(v) for v in summary.sessions])
    ax.set_xlabel("simulated training sessions (log scale)")
    ax.set_ylabel("exercise macro-F1")
    ax.set_ylim(0.5, 1)
    ax.set_title("Learning curve: softmax regression, session-normalised")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "fig_learning_curve.png", dpi=130)
    plt.close(fig)
    return summary, soft


# ----------------------------------------------------------------------------- F. unfamiliar-rep detector

def task_unfamiliar_reps(train, val, test, exercise_model, out, log):
    """Gaussian mixture (EM) on the training reps; a rep is "unfamiliar" if its log-likelihood is below the 1st
    percentile of what NEW people score (leave-one-donor-group-out). Scenarios show what it catches; all faults
    here are SIMULATED by changing the features of normal test reps."""
    log("F. Unfamiliar-rep detector (Gaussian mixture, EM)")
    groups = train.donor_person_id.to_numpy()
    detector = scratch.UnfamiliarRepDetector(random_state=RANDOM_STATE).fit(train[FEATURES].to_numpy(), groups)
    log("  components: " + ", ".join(f"{k}: BIC {detector.bic_[k]:,.0f} / held-out log-lik {detector.cv_log_likelihood_[k]:.2f}"
                                     for k in detector.bic_)
        + f" -> {detector.gmm_.n_components} (by held-out log-likelihood; BIC alone would pick {min(detector.bic_, key=detector.bic_.get)})")
    pd.DataFrame({"components": list(detector.bic_), "bic": list(detector.bic_.values()),
                  "held_out_log_likelihood": list(detector.cv_log_likelihood_.values())}).to_csv(
        out / "unfamiliar_rep_components.csv", index=False)

    def shifted(frame, columns, add=0.0, scale=1.0):
        frame = frame.copy()
        frame[columns] = frame[columns] * scale + add
        return frame

    level = [f for f in FEATURES if f.endswith(("_p10", "_p90"))]
    central = [f"central_{s}" for s in ["std", "range", "mean_abs_slope", "end_minus_start"]]
    scenarios = {
        "validation reps (normal)": val,
        "test reps (normal)": test,
        "sensor drift: resistance level +10% (simulated)": shifted(test, level, add=10.0),
        "sensor drift: resistance level +25% (simulated)": shifted(test, level, add=25.0),
        "loose brace: central sensor signal halved (simulated)": shifted(test, central, scale=0.5),
    }
    rows = [{"scenario": name, "reps": len(frame), "flagged_share": float(detector.is_unfamiliar(frame[FEATURES].to_numpy()).mean())}
            for name, frame in scenarios.items()]
    # A movement the detector never saw: fit without sit-to-stand, then show it sit-to-stand reps.
    keep = (train.exercise != "sit_to_stand").to_numpy()
    partial = scratch.UnfamiliarRepDetector(random_state=RANDOM_STATE).fit(train[FEATURES].to_numpy()[keep], groups[keep])
    for name, frame in [("new movement: sit-to-stand, detector trained without it", test[test.exercise == "sit_to_stand"]),
                        ("  (same detector, familiar heel slides / knee extensions)", test[test.exercise != "sit_to_stand"])]:
        rows.append({"scenario": name, "reps": len(frame), "flagged_share": float(partial.is_unfamiliar(frame[FEATURES].to_numpy()).mean())})
    table = pd.DataFrame(rows)
    for r in table.itertuples():
        log(f"  {r.scenario:58s} {r.flagged_share:6.1%} of {r.reps} reps flagged")
    # Are flagged normal reps also the ones the exercise model gets wrong more often?
    flagged = detector.is_unfamiliar(test[FEATURES].to_numpy())
    pred = exercise_model.predict(feature_matrix(test, "session-normalised"))
    correct = pred == test.exercise.to_numpy()
    accuracy = {"flagged": float(correct[flagged].mean()) if flagged.any() else np.nan,
                "not_flagged": float(correct[~flagged].mean())}
    log(f"  exercise accuracy on test reps: flagged {accuracy['flagged']:.2f} vs not flagged {accuracy['not_flagged']:.2f}")
    table.to_csv(out / "unfamiliar_rep_detector.csv", index=False)
    plot_unfamiliar(table, detector.gmm_.n_components, out / "fig_unfamiliar_reps.png")
    return table, accuracy


def plot_unfamiliar(table, n_components, path):
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.barh(range(len(table)), table.flagged_share, color=["#8fb3d9"] * 2 + ["#d9822b"] * 3 + ["#c0392b", "#8fb3d9"])
    ax.set_yticks(range(len(table)), table.scenario.str.strip())
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of reps flagged as unfamiliar")
    ax.set_title(f"Unfamiliar-rep detector (Gaussian mixture, {n_components} component{'s' if n_components > 1 else ''})", loc="right")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------- logic checks

def logic_checks(train, ex_results, ex_report, sev_results, severity_models, rom_pred, curve, unfamiliar, log):
    """Do the data and the models behave the way common sense says they should?

    Hypotheses: a less healthy knee moves slower and through a smaller range, so
    baseline -> moderate -> severe should mean longer reps and a smaller range of motion, in the data AND in
    what the models predict. Every row is OK or FLAG; a FLAG needs an explanation in the report."""
    log("D. Logic checks")
    rows = []

    def check(name, value, expected, ok):
        rows.append({"check": name, "value": value, "expected": expected, "status": "OK" if ok else "FLAG"})
        log(f"  [{'OK' if ok else 'FLAG'}] {name}: {value} (expected {expected})")

    def ordered(values, increasing):
        return all((a < b) if increasing else (a > b) for a, b in zip(values, values[1:]))

    eligible = train[train.severity_eligible == 1]
    for exercise in ["heel_slide", "seated_knee_extension"]:
        part = eligible[eligible.exercise == exercise]
        dur = [part[part.movement_label == s].duration_s.median() for s in SEVERITY]
        rom = [part[part.movement_label == s].simulated_rom_deg.median() for s in SEVERITY]
        check(f"data, {exercise}: median rep duration (s) baseline/moderate/severe",
              " / ".join(f"{v:.2f}" for v in dur), "increasing", ordered(dur, True))
        check(f"data, {exercise}: median range of motion (deg) baseline/moderate/severe",
              " / ".join(f"{v:.0f}" for v in rom), "decreasing", ordered(rom, False))

        # The tuned severity model (raw features, best tuning score) on the test reps.
        res = sev_results[(sev_results.task == f"severity_{exercise}") & (sev_results.features == "raw")
                          & ~sev_results.model.str.contains("baseline")]
        name = res.loc[res.tuning_macro_f1.idxmax(), "model"]
        fitted, X_test, frame = severity_models[exercise]
        model, cols = fitted[name]
        pred = model.predict(X_test[:, cols])
        dur_pred = [frame.duration_s.to_numpy()[pred == s].mean() if (pred == s).any() else np.nan for s in SEVERITY]
        check(f"model ({name}), {exercise}: mean duration of test reps predicted baseline/moderate/severe",
              " / ".join(f"{v:.2f}" for v in dur_pred), "increasing", ordered(dur_pred, True))
        truth = frame.movement_label.to_numpy()
        miss = {s: float(np.mean(pred[truth == s] == "baseline")) for s in ["moderate", "severe"]}
        check(f"model ({name}), {exercise}: share called baseline, true moderate vs true severe",
              f"{miss['moderate']:.0%} vs {miss['severe']:.0%}", "severe missed less often than moderate",
              miss["severe"] <= miss["moderate"])
        # Range-of-motion regressor (held-out donor groups): predicted ROM should fall with severity.
        m = (train.exercise == exercise).to_numpy() & (train.severity_eligible == 1).to_numpy()
        rp = [rom_pred[m & (train.movement_label == s).to_numpy()].mean() for s in SEVERITY]
        check(f"range-of-motion model, {exercise}: mean predicted ROM (deg) baseline/moderate/severe",
              " / ".join(f"{v:.0f}" for v in rp), "decreasing", ordered(rp, False))

    best_raw = ex_results[ex_results.features == "raw"].tuning_macro_f1.max()
    best_norm = ex_results[ex_results.features == "session-normalised"].tuning_macro_f1.max()
    check("exercise: best tuning macro-F1, raw vs session-normalised", f"{best_raw:.3f} vs {best_norm:.3f}",
          "normalisation helps (it removes each person's offset)", best_norm >= best_raw)
    for c in EXERCISES:
        r = ex_report[f"{c}_recall"]
        check(f"exercise, selected model: recall of {c} on test", f"{r:.2f}", "at least 0.5", r >= 0.5)
    real = ex_results[~ex_results.model.str.contains("baseline")]
    floor = ex_results[ex_results.model.str.contains("majority")].test_macro_f1.max()
    check("exercise: every real model beats the majority baseline on test",
          f"worst {real.test_macro_f1.min():.2f} vs majority {floor:.2f}", "all above", bool((real.test_macro_f1 > floor).all()))
    gain = curve.test_macro_f1_mean.iloc[-1] - curve.test_macro_f1_mean.iloc[0]
    check("learning curve: test macro-F1 gain from fewest to all sessions", f"{gain:+.3f}", "not negative", gain >= -0.01)
    gap = curve.train_macro_f1_mean.iloc[-1] - curve.test_macro_f1_mean.iloc[-1]
    check("learning curve: training minus test macro-F1 at full size", f"{gap:.3f}", "small gap (< 0.15) = no heavy overfitting", gap < 0.15)
    table, accuracy = unfamiliar
    share = dict(zip(table.scenario, table.flagged_share))
    normal = share["test reps (normal)"]
    check("unfamiliar reps: normal test reps flagged", f"{normal:.1%}", "low (< 10%)", normal < 0.10)
    loose = share["loose brace: central sensor signal halved (simulated)"]
    check("unfamiliar reps: loose brace (weak central signal) flagged", f"{loose:.1%}", "far more than normal reps", loose > 3 * normal)
    # A slow rise in resistance level looks like "a person whose readings sit higher": one rep cannot show it.
    # That is the job of the batch drift check (deploy/knee-demo/ops/drift_check.py), so this row only reports.
    drift = share["sensor drift: resistance level +25% (simulated)"]
    rows.append({"check": "unfamiliar reps: simulated resistance-level drift (+25%) flagged", "value": f"{drift:.1%}",
                 "expected": "not required: level drift is caught by the batch drift check, not per rep", "status": "INFO"})
    log(f"  [INFO] level drift flagged per rep: {drift:.1%} (caught by the batch drift check instead)")
    new = share["new movement: sit-to-stand, detector trained without it"]
    check("unfamiliar reps: never-seen movement flagged", f"{new:.1%}", "far more than normal reps", new > 3 * normal)
    check("unfamiliar reps: exercise accuracy, flagged vs not flagged", f"{accuracy['flagged']:.2f} vs {accuracy['not_flagged']:.2f}",
          "flagged reps are harder", bool(accuracy["flagged"] < accuracy["not_flagged"]))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- main

FIGURES_MD = """# Figures: synthetic-cohort model study

All figures are produced by one command, from the `knee-rehab-ml` folder:

    python scripts/run_synthetic_study.py

Data: `DATA/{dataset}` (simulated sessions). Seeds fixed (`RANDOM_STATE = 0`).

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
"""


def main(argv=None):
    global WORKERS
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / "synthetic_study")
    parser.add_argument("--workers", type=int, default=WORKERS,
                        help=f"parallel worker processes (default {WORKERS}, about 85%% of CPU cores; 1 = no parallelism)")
    args = parser.parse_args(argv)
    WORKERS = args.workers
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    lines = []

    def log(text):
        print(text, flush=True)
        lines.append(text)

    keys = ["session_id", "rep_id", "side"]
    train = pd.read_csv(args.data / "combined" / "exercise_all_scenarios_unique_features.csv")
    targets = pd.read_csv(args.data / "combined" / "repetitions_all.csv", usecols=keys + ["simulated_rom_deg"])
    train = train.merge(targets, on=keys, how="left", validate="one_to_one")
    heldout = pd.read_csv(args.data / "evaluation" / "heldout_synthetic_features.csv")
    val, test = heldout[heldout.split == "validation"], heldout[heldout.split == "test"]
    log(f"dataset {args.data.resolve().name}; {WORKERS} worker processes")
    log(f"train {len(train)} reps from {train.session_id.nunique()} simulated sessions; "
        f"validation {len(val)}; test {len(test)}")

    ex_tuning, ex_results, ex_report, ex_selected = task_exercise(train, val, test, args.out, log)
    severity_models = {}
    sev_tuning, sev_results = task_severity(train, val, test, args.out, log, severity_models)
    rom_folds, rom_summary, rom_best, rom_pred = task_range_of_motion(train, args.out, log)
    curve, curve_model = task_training_curves(train, val, test, args.out, log)
    curve.to_csv(args.out / "learning_curve.csv", index=False)
    unfamiliar = task_unfamiliar_reps(train, val, test, curve_model, args.out, log)
    checks = logic_checks(train, ex_results, ex_report, sev_results, severity_models, rom_pred, curve, unfamiliar, log)
    checks.to_csv(args.out / "logic_checks.csv", index=False)

    pd.concat([ex_tuning, sev_tuning]).to_csv(args.out / "tuning_all.csv", index=False)
    ex_results.to_csv(args.out / "exercise_results.csv", index=False)
    sev_results.to_csv(args.out / "severity_results.csv", index=False)
    rom_folds.to_csv(args.out / "rom_per_group.csv", index=False)
    rom_summary.to_csv(args.out / "rom_summary.csv", index=False)
    (args.out / "FIGURES.md").write_text(FIGURES_MD.format(dataset=args.data.resolve().name), encoding="utf-8")
    summary = {"dataset": args.data.resolve().name,
               "exercise_selected_model": ex_selected,
               "exercise_test": {k: round(v, 4) for k, v in ex_report.items() if isinstance(v, float)},
               "range_of_motion_best": rom_best,
               "logic_checks_flagged": int((checks.status == "FLAG").sum()),
               "seconds": round(time.time() - started)}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.out / "run_log.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    shown = args.out.resolve().relative_to(ROOT) if args.out.resolve().is_relative_to(ROOT) else args.out.name
    log(f"done in {summary['seconds']} s -> {shown}")


if __name__ == "__main__":
    main()
