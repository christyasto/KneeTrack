"""Is the random forest still the best model for the two-knee live guess? Every classifier family, same data.

    python scripts/run_live_both_families.py      # about 20 min on 16 CPU threads

Same recordings, splits and 55 two-knee features as scripts/run_live_both.py, at the window it chose (1 s,
a guess every 0.1 s). Each of our NumPy model families is tuned on validation (P07) over a small grid, the best
setting of each is refitted and scored once on test (P08). The choice between families is made on validation;
the test column is reported for every family only so the ranking can be checked.

Scores: per-guess macro-F1 against the rep truth (the model's own target). The family's best setting is also
run through the exercise memory chosen for the forest (meta "memory" in the model file) and scored against the
block truth, as the live screen uses it.

Outputs: reports/live_both/families_validation.csv, families_test.csv.
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parents[1]
for path in (PKG / "src", PKG / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from kneeml import live_both as lb  # noqa: E402
from kneeml import live_window as lw  # noqa: E402
from kneeml import scratch  # noqa: E402
import run_live_both as both  # noqa: E402
import run_live_memory as memory  # noqa: E402
import run_live_window as one  # noqa: E402

REPORTS = PKG / "reports" / "live_both"
RS = one.RANDOM_STATE


def families():
    """name -> (factory, grid). The forest's grid is the one run_live_both.py searched."""
    return {
        "majority (baseline)": (lambda: scratch.MajorityClass(), {}),
        "softmax regression": (lambda l2: scratch.SoftmaxRegression(l2=l2), {"l2": [1e-4, 1e-3, 1e-2, 1e-1]}),
        "linear SVM (hinge loss)": (lambda l2: scratch.LinearSVM(l2=l2), {"l2": [1e-3, 1e-2, 1e-1]}),
        "naive Bayes": (lambda: scratch.GaussianNaiveBayes(), {}),
        "PCA + naive Bayes": (lambda n_components: scratch.WithPCA(scratch.GaussianNaiveBayes(), n_components=n_components),
                              {"n_components": [0.90, 0.95, 0.99]}),
        "k-nearest neighbours": (lambda k: scratch.KNearestNeighbours(k=k), {"k": [5, 15, 31]}),
        "decision tree": (lambda max_depth, min_samples_leaf: scratch.DecisionTree(
            max_depth=max_depth, min_samples_leaf=min_samples_leaf), {"max_depth": [5, 8, 12, None], "min_samples_leaf": [5, 20]}),
        "random forest": (lambda min_samples_leaf: one.forest(min_samples_leaf, one.N_TREES), {"min_samples_leaf": list(one.LEAF_GRID)}),
    }


def grid(params):
    return [dict(zip(params, values)) for values in product(*params.values())] or [{}]


def probabilities(model, X):
    """Class probabilities in live_window.CLASSES order; k-NN in small chunks to bound memory.
    The linear SVM has no probabilities: its predicted class counts as probability 1."""
    if not hasattr(model, "predict_proba"):
        pred = model.predict(X)
        return np.column_stack([(pred == c).astype(float) for c in lw.CLASSES])
    if isinstance(model, scratch.KNearestNeighbours):
        p = np.vstack([model.predict_proba(X[i:i + 20000], chunk=200) for i in range(0, len(X), 20000)])
        out = np.zeros((len(X), len(lw.CLASSES)))
        for j, c in enumerate(model.classes_):
            out[:, lw.CLASSES.index(str(c))] = p[:, j]
        return out
    return one.probabilities(model, X)


def _fit_job(job):
    name, params, Xtr, ytr, X_eval = job
    started = time.time()
    model = families()[name][0](**params).fit(Xtr, ytr)
    return name, params, [probabilities(model, X) for X in X_eval], time.time() - started


def run(jobs, workers):
    with ProcessPoolExecutor(min(workers, len(jobs))) as pool:
        return list(pool.map(_fit_job, jobs))


def main():
    workers = max(1, int((os.cpu_count() or 2) * 0.85))
    started = time.time()
    model_file = lw.ForestArrays.load(PKG / "build" / "live_both" / "live_both_model.npz")
    w, frames = model_file.meta["window_s"], model_file.meta["smoothing_frames"]
    mem = model_file.meta.get("memory", {"hold_factor": 0.0, "boost": 0.0})
    sessions = both.build_windows(workers, quick=False)
    Xtr, ytr, _, _ = both.stack(sessions, "train", w)
    Xva, yva, _, rva = both.stack(sessions, "validation", w)
    Xte, yte, gte, rte = both.stack(sessions, "test", w)
    log = one.log
    log(f"window {w} s, smoothing {frames}; train {len(ytr)}, validation {len(yva)}, test {len(yte)} guesses")

    # 1. Tune every family on validation.
    jobs = [(name, params, Xtr, ytr, [Xva]) for name, (_, g) in families().items() for params in grid(g)]
    log(f"tuning {len(jobs)} settings")
    rows = []
    for name, params, (p,), seconds in run(jobs, workers):
        f1 = both.macro_f1(yva, both.CLASSES[both.smooth(p, rva, frames).argmax(1)])
        rows.append({"family": name, "setting": json.dumps(params), "validation_macro_f1": f1, "fit_s": round(seconds)})
        log(f"  {name:24s} {json.dumps(params):45s} validation macro-F1 {f1:.3f}")
    one.write_csv(REPORTS / "families_validation.csv", rows)

    # 2. The best setting of each family, refitted and scored once on test.
    best = {}
    for r in rows:
        if r["family"] not in best or r["validation_macro_f1"] > best[r["family"]]["validation_macro_f1"]:
            best[r["family"]] = r
    jobs = [(name, json.loads(r["setting"]), Xtr, ytr, [Xte]) for name, r in best.items()]
    yb = np.concatenate([memory.block_labels(r["label"])[r["ends"]] for _, r in rte])
    test_rows = []
    for name, params, (p,), _ in run(jobs, workers):
        p = both.smooth(p, rte, frames)
        pred = both.CLASSES[p.argmax(1)]
        low, high = scratch.bootstrap_interval(yte, pred, gte, both.macro_f1)
        shown, start = [], 0
        for _, r in rte:
            n = len(r["y"])
            shown.append(lb.apply_memory(p[start:start + n], lw.CLASSES, **mem)[0])
            start += n
        test_rows.append({"family": name, "setting": json.dumps(params),
                          "validation_macro_f1": best[name]["validation_macro_f1"], "test_macro_f1": both.macro_f1(yte, pred),
                          "test_macro_f1_low": low, "test_macro_f1_high": high,
                          "test_block_macro_f1_with_memory": both.macro_f1(yb, np.concatenate(shown))})
    test_rows.sort(key=lambda r: -r["validation_macro_f1"])
    one.write_csv(REPORTS / "families_test.csv", test_rows)
    for r in test_rows:
        log(f"{r['family']:24s} validation {r['validation_macro_f1']:.3f}  test {r['test_macro_f1']:.3f} "
            f"[{r['test_macro_f1_low']:.3f}-{r['test_macro_f1_high']:.3f}]  with memory (block) "
            f"{r['test_block_macro_f1_with_memory']:.3f}")
    log(f"done in {(time.time() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()
