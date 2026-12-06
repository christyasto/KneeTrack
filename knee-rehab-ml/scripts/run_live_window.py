"""Live exercise guess: train and test the sliding-window classifier (kneeml/live_window.py).

    python scripts/run_live_window.py              # full run, about 5 min on 16 CPU threads
    python scripts/run_live_window.py --quick      # smoke run: few sessions, few trees

What it does:
  1. Stitches every simulated V2.3 session into continuous per-leg recordings, exactly as the deployed build does
     (kneeml/app_recordings.py, same per-session seeds): 300 training sessions (donor groups P01-P06),
     30 validation sessions (P07) and 30 test sessions (P08). Every sample carries its true label.
  2. Cuts windows of the last W seconds, computes 27 causal features (live_window.FEATURE_NAMES) and labels each
     window by what is happening at its last sample. Training windows every 0.5 s; validation and test windows
     every 0.1 s, the live update rate.
  3. Tunes on validation only: window length (1, 2, 3 s) x feature set (all, without absolute levels) x
     random-forest leaf size, then how many recent guesses to average (smoothing).
     Compared against: always "none" (majority), a movement rule (moving -> most common exercise), and
     softmax regression on the same features.
  4. Refits the chosen forest and tests it once on P08: per-guess scores, scores by how far into the rep the
     guess is, time until the right label appears and holds, and flicker.
  5. Exports the model for the web app (build/live_window/live_window_model.npz, NumPy only) and checks that
     LiveClassifier, fed sample by sample, gives the same guesses as the batch evaluation.

Outputs: reports/live_window/ (tables, figures, summary.json); build/live_window/ (model file, git-ignored).
"""
import argparse
import csv
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parents[1]
if str(PKG / "src") not in sys.path:
    sys.path.insert(0, str(PKG / "src"))

from kneeml import app_recordings as ar  # noqa: E402
from kneeml import live_window as lw  # noqa: E402
from kneeml import scratch  # noqa: E402

RANDOM_STATE = 20261125
WINDOWS_S = (1.0, 2.0, 3.0)
TRAIN_HOP_S = 0.5
EVAL_HOP_S = 0.1                         # live: a new guess every 0.1 s
FIRST_END = int(max(WINDOWS_S) * ar.HZ) - 1   # every window length is scored on the same guesses
LEAF_GRID = (5, 20)
SMOOTHING_GRID = (1, 3, 5, 10)           # guesses averaged (x 0.1 s)
STABLE_FRAMES = 5                        # "right and holds" = right for 0.5 s in a row
N_TREES, MAX_DEPTH = 40, 25
EXERCISES = lw.CLASSES[:3]
QUARTERS = ["0_25", "25_50", "50_75", "75_100"]   # parts of a rep, % of its duration
COLOURS = {"heel_slide": "#257de0", "seated_knee_extension": "#f47230", "sit_to_stand": "#00b894",
           "none_detected": "#c8c8c8"}
NAMES = {"heel_slide": "Heel slide", "seated_knee_extension": "Seated knee extension",
         "sit_to_stand": "Sit-to-stand", "none_detected": "None (rest, transition, walking)"}


def log(*parts):
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


def session_seed(session_id):
    """Same seed as scripts/build_app_model.py, so the recordings are the deployed build's recordings."""
    return int(hashlib.sha256(session_id.encode()).hexdigest()[:8], 16)


# ----------------------------------------------------------------------------- 1-2. recordings -> windows

def _windows_job(job):
    info, reps = job
    streams = ar.stitch_session(reps, session_seed(info["session_id"]))
    hop = int(round((TRAIN_HOP_S if info["split"] == "train" else EVAL_HOP_S) * ar.HZ))
    legs = []
    for side in "LR":
        s = streams[side]
        prep = lw.prepare(s["ohms"], s["time"])
        ends = np.arange(FIRST_END, len(s["time"]), hop)
        leg = {"side": side, "ends": ends, "y": lw.window_labels(s["label"], ends),
               "X": {w: lw.window_features(prep, ends, w) for w in WINDOWS_S}}   # float64, as live
        if info["split"] != "train":           # per-sample truth, for the per-rep analysis
            leg["label"] = np.array(s["label"], dtype=object)
            leg["rep_id"] = np.array(s["rep_id"], dtype=object)
            leg["z"] = prep["z"].astype(np.float32)
        legs.append(leg)
    return info, legs


def build_windows(workers, quick):
    jobs = []
    for split in ["train", "validation", "test"]:
        sessions = ar.training_sessions() if split == "train" else ar.heldout_sessions(split)
        for i, (info, reps) in enumerate(sessions):
            if quick and i % (25 if split == "train" else 5):
                continue
            jobs.append(({**info, "split": split}, reps))
    with ProcessPoolExecutor(workers) as pool:
        sessions = list(pool.map(_windows_job, jobs, chunksize=2))
    for split in ["train", "validation", "test"]:
        n = sum(1 for info, _ in sessions if info["split"] == split)
        w = sum(len(leg["y"]) for info, legs in sessions if info["split"] == split for leg in legs)
        log(f"{split}: {n} sessions, {w} windows")
    return sessions


def stack(sessions, split, window_s, columns):
    X, y, groups, legs = [], [], [], []
    for info, ls in sessions:
        if info["split"] != split:
            continue
        for leg in ls:
            X.append(leg["X"][window_s][:, columns])
            y.append(leg["y"])
            groups += [info["session_id"]] * len(leg["y"])
            legs.append((info, leg))
    return np.vstack(X), np.concatenate(y), np.array(groups), legs


# ----------------------------------------------------------------------------- 3. models

def forest(leaf, n_trees):
    return scratch.RandomForest("classification", n_estimators=n_trees, max_depth=MAX_DEPTH, min_samples_leaf=leaf,
                                max_features="sqrt", random_state=RANDOM_STATE)


def probabilities(model, X):
    """Class probabilities in live_window.CLASSES order (a class missing from training gets 0)."""
    p = model.predict_proba(X)
    out = np.zeros((len(X), len(lw.CLASSES)))
    for j, c in enumerate(model.classes_):
        out[:, lw.CLASSES.index(str(c))] = p[:, j]
    return out


def smooth_per_leg(p, legs, frames):
    """Average guesses within each leg's stream only (never across recordings)."""
    out, start = np.empty_like(p), 0
    for _, leg in legs:
        n = len(leg["y"])
        out[start:start + n] = lw.smooth_probabilities(p[start:start + n], frames)
        start += n
    return out


def macro_f1(y, pred):
    return scratch.macro_f1(y, pred, lw.CLASSES)


def _fit_job(job):
    window_s, set_name, leaf, n_trees, Xtr, ytr, Xva = job
    model = forest(leaf, n_trees).fit(Xtr, ytr)
    return window_s, set_name, leaf, probabilities(model, Xva), sum(len(t.left_) for t in model.trees_)


def movement_rule(X, active_column, exercise):
    return np.where(X[:, active_column] > lw.ACTIVITY_THRESHOLD, exercise, "none_detected")


def tune(sessions, workers, n_trees):
    rows, jobs = [], []
    data = {}
    for w in WINDOWS_S:
        for set_name, columns in lw.FEATURE_SETS.items():
            Xtr, ytr, _, _ = stack(sessions, "train", w, columns)
            Xva, yva, gva, lva = stack(sessions, "validation", w, columns)
            data[(w, set_name)] = (Xtr, ytr, Xva, yva, gva, lva)
            jobs += [(w, set_name, leaf, n_trees, Xtr, ytr, Xva) for leaf in LEAF_GRID]
    log(f"tuning {len(jobs)} forests ({n_trees} trees each)")
    with ProcessPoolExecutor(min(workers, len(jobs))) as pool:
        results = list(pool.map(_fit_job, jobs))
    probs = {}
    for w, set_name, leaf, p, nodes in results:
        yva, lva = data[(w, set_name)][3], data[(w, set_name)][5]
        f1 = macro_f1(yva, np.array(lw.CLASSES)[p.argmax(1)])
        probs[(w, set_name, leaf)] = p
        rows.append({"model": "random_forest", "window_s": w, "feature_set": set_name, "min_samples_leaf": leaf,
                     "smoothing_frames": 1, "validation_macro_f1": f1, "nodes": nodes})
        log(f"  forest W={w}s {set_name:10s} leaf={leaf:2d}: validation macro-F1 {f1:.3f} ({nodes} nodes)")
    best = max((r for r in rows), key=lambda r: r["validation_macro_f1"])
    key = (best["window_s"], best["feature_set"], best["min_samples_leaf"])
    yva, lva = data[key[:2]][3], data[key[:2]][5]
    smoothing_rows = []
    for frames in SMOOTHING_GRID:
        pred = np.array(lw.CLASSES)[smooth_per_leg(probs[key], lva, frames).argmax(1)]
        f1 = macro_f1(yva, pred)
        smoothing_rows.append({"model": "random_forest (smoothing step)", "window_s": key[0], "feature_set": key[1],
                               "min_samples_leaf": key[2], "smoothing_frames": frames, "validation_macro_f1": f1,
                               "nodes": best["nodes"]})
        log(f"  smoothing {frames:2d} guesses ({frames * EVAL_HOP_S:.1f} s): validation macro-F1 {f1:.3f}")
    rows += smoothing_rows
    # Ties (to 3 decimals) go to less smoothing: it adds less delay.
    smoothing = max(smoothing_rows, key=lambda r: (round(r["validation_macro_f1"], 3), -r["smoothing_frames"]))
    chosen = {"window_s": key[0], "feature_set": key[1], "min_samples_leaf": key[2],
              "smoothing_frames": smoothing["smoothing_frames"],
              "validation_macro_f1": smoothing["validation_macro_f1"]}

    # Comparison models on the chosen window and feature set (validation only, reported in tuning.csv).
    Xtr, ytr, Xva, yva, _, _ = data[key[:2]]
    softmax = scratch.SoftmaxRegression().fit(Xtr, ytr)
    rows.append({"model": "softmax_regression", "window_s": key[0], "feature_set": key[1],
                 "validation_macro_f1": macro_f1(yva, softmax.predict(Xva))})
    rows.append({"model": "majority (always none)", "validation_macro_f1":
                 macro_f1(yva, scratch.MajorityClass().fit(Xtr, ytr).predict(Xva))})
    return chosen, rows


# ----------------------------------------------------------------------------- 4. test

def rep_table(legs, pred, frames_hz=1 / EVAL_HOP_S):
    """One row per true rep in the test legs: how quickly and how steadily the live guess got it right."""
    out, start = [], 0
    for info, leg in legs:
        n = len(leg["y"])
        p = pred[start:start + n]
        start += n
        ends = leg["ends"]
        rid = leg["rep_id"]
        for rep in sorted(set(rid.tolist()) - {""}):
            where = np.flatnonzero(rid == rep)
            a, b = where[0], where[-1]
            truth = leg["label"][a]
            inside = (ends >= a) & (ends <= b)
            guesses = p[inside]
            if not len(guesses):
                continue
            right = guesses == truth
            run, first_stable = 0, None
            for k, ok in enumerate(right):
                run = run + 1 if ok else 0
                if run == STABLE_FRAMES:
                    first_stable = k - STABLE_FRAMES + 1
                    break
            quarter = np.minimum(((ends[inside] - a) / max(b - a, 1) * 4).astype(int), 3)
            values, counts = np.unique(guesses, return_counts=True)
            out.append({"session_id": info["session_id"], "severity": info["scenario_label"], "side": leg["side"],
                        "rep_id": rep, "exercise": truth, "duration_s": (b - a + 1) / ar.HZ,
                        "share_right": float(right.mean()),
                        "first_stable_right_s": None if first_stable is None else
                        float((ends[inside][first_stable] - a) / ar.HZ),
                        "majority_guess": str(values[counts.argmax()]),
                        "label_changes": int(np.sum(guesses[1:] != guesses[:-1])),
                        **{f"right_{q}": float(right[quarter == k].mean()) if np.any(quarter == k) else None
                           for k, q in enumerate(QUARTERS)}})
    return out


def test(sessions, chosen, n_trees, workers, reports, build):
    columns = lw.FEATURE_SETS[chosen["feature_set"]]
    w = chosen["window_s"]
    Xtr, ytr, _, _ = stack(sessions, "train", w, columns)
    Xte, yte, gte, lte = stack(sessions, "test", w, columns)
    model = forest(chosen["min_samples_leaf"], n_trees).fit(Xtr, ytr)
    p_raw = probabilities(model, Xte)
    p = smooth_per_leg(p_raw, lte, chosen["smoothing_frames"])
    pred = np.array(lw.CLASSES)[p.argmax(1)]

    report = scratch.classification_report(yte, pred, lw.CLASSES)
    low, high = scratch.bootstrap_interval(yte, pred, gte, macro_f1)
    # Baselines and the comparison model, on the same test guesses.
    Xall, _, _, _ = stack(sessions, "train", w, lw.FEATURE_SETS["all"])
    Xte_all, _, _, _ = stack(sessions, "test", w, lw.FEATURE_SETS["all"])
    active = lw.FEATURE_NAMES.index("activity_now")
    moving_train = Xall[:, active] > lw.ACTIVITY_THRESHOLD
    common = max(EXERCISES, key=lambda c: np.sum(ytr[moving_train] == c))
    softmax = scratch.SoftmaxRegression().fit(Xtr, ytr)
    baselines = {
        "majority (always none)": macro_f1(yte, np.full(len(yte), "none_detected")),
        f"movement rule (moving -> {common})": macro_f1(yte, movement_rule(Xte_all, active, common)),
        "softmax regression (same features, same smoothing)": macro_f1(
            yte, np.array(lw.CLASSES)[smooth_per_leg(probabilities(softmax, Xte), lte, chosen["smoothing_frames"]).argmax(1)]),
        "random forest without smoothing": macro_f1(yte, np.array(lw.CLASSES)[p_raw.argmax(1)]),
    }

    reps = rep_table(lte, pred)
    write_csv(reports / "test_reps.csv", reps)
    per_class = [{"class": c, "precision": report[f"{c}_precision"], "recall": report[f"{c}_recall"],
                  "f1": report[f"{c}_f1"], "support": int(np.sum(yte == c))} for c in lw.CLASSES]
    write_csv(reports / "test_per_class.csv", per_class)
    matrix = scratch.confusion_matrix(yte, pred, lw.CLASSES)
    write_csv(reports / "test_confusion.csv", [{"true": c, **dict(zip(lw.CLASSES, map(int, row)))}
                                               for c, row in zip(lw.CLASSES, matrix)])

    def rep_summary(rows):
        stable = [r["first_stable_right_s"] for r in rows if r["first_stable_right_s"] is not None]
        maj = [r["majority_guess"] for r in rows]
        return {"reps": len(rows),
                "share_of_guesses_right_during_rep": float(np.mean([r["share_right"] for r in rows])),
                "reps_right_and_holding_before_rep_ends": len(stable) / len(rows),
                "median_s_from_rep_start_to_right_and_holding": float(np.median(stable)) if stable else None,
                "median_rep_duration_s": float(np.median([r["duration_s"] for r in rows])),
                "rep_majority_vote_accuracy": float(np.mean([m == r["exercise"] for m, r in zip(maj, rows)])),
                "label_changes_per_rep": float(np.mean([r["label_changes"] for r in rows])),
                **{f"share_right_{q}": float(np.nanmean([np.nan if r[f'right_{q}'] is None else r[f'right_{q}'] for r in rows]))
                   for q in QUARTERS}}

    by_exercise = [{"exercise": e, **rep_summary([r for r in reps if r["exercise"] == e])} for e in EXERCISES]
    by_severity = []
    for sev in ar.SEVERITIES:
        idx = np.array([info["scenario_label"] == sev for info, leg in lte for _ in leg["y"]])
        by_severity.append({"severity": sev, "guesses": int(idx.sum()), "macro_f1": macro_f1(yte[idx], pred[idx]),
                            **{k: v for k, v in rep_summary([r for r in reps if r["severity"] == sev]).items()
                               if k in ("reps", "reps_right_and_holding_before_rep_ends",
                                        "median_s_from_rep_start_to_right_and_holding")}})
    write_csv(reports / "test_by_exercise.csv", by_exercise)
    write_csv(reports / "test_by_severity.csv", by_severity)

    # Flicker outside reps too: label changes per minute of recording, guess vs truth.
    changes_pred = changes_true = 0
    minutes, start = 0.0, 0
    for _, leg in lte:
        n = len(leg["y"])
        changes_pred += int(np.sum(pred[start + 1:start + n] != pred[start:start + n - 1]))
        changes_true += int(np.sum(leg["y"][1:] != leg["y"][:-1]))
        minutes += n * EVAL_HOP_S / 60
        start += n

    figures(lte, pred, p, reps, matrix, reports, chosen)
    export_and_check(model, chosen, sessions, lte, pred, build, reports)
    return {"guesses": int(len(yte)), "sessions": int(len(set(gte))), "per_guess": report,
            "macro_f1": report["macro_f1"], "macro_f1_95ci": [low, high], "baselines": baselines,
            "reps": rep_summary(reps), "by_exercise": by_exercise, "by_severity": by_severity,
            "label_changes_per_minute": {"live_guess": changes_pred / minutes, "truth": changes_true / minutes}}


# ----------------------------------------------------------------------------- 5. export + live check

def export_and_check(model, chosen, sessions, lte, pred, build, reports):
    meta = {**chosen, "hop_s": EVAL_HOP_S, "feature_names": [lw.FEATURE_NAMES[i] for i in lw.FEATURE_SETS[chosen["feature_set"]]],
            "classes": lw.CLASSES, "trained_on": "V2.3 simulated cohort, 300 training sessions (donor groups P01-P06)",
            "random_state": RANDOM_STATE}
    arrays = lw.ForestArrays.from_forest(model, meta)
    build.mkdir(parents=True, exist_ok=True)
    path = build / "live_window_model.npz"
    arrays.save(path)
    loaded = lw.ForestArrays.load(path)

    # Replay one test leg sample by sample, in Bluetooth-sized packets of 8, and compare with the batch guesses.
    info, leg = lte[0]
    reps = {i["session_id"]: r for i, r in ar.heldout_sessions("test")}[info["session_id"]]
    s = ar.stitch_session(reps, session_seed(info["session_id"]))[leg["side"]]
    live = lw.LiveClassifier(loaded)
    guesses = []
    for k in range(0, len(s["time"]), 8):
        guesses += live.push(s["time"][k:k + 8], s["ohms"][k:k + 8])
    first = max(int(round(chosen["window_s"] * ar.HZ)) - 1, int(lw.CALIBRATION_S * ar.HZ))
    live_ends = first + np.arange(len(guesses)) * int(round(EVAL_HOP_S * ar.HZ))
    batch = dict(zip(leg["ends"].tolist(), pred[:len(leg["y"])].tolist()))
    # The batch run starts at the 3 s mark for every window length, so its smoothing starts later than live's:
    # compare after both have a full smoothing history.
    settle = FIRST_END + chosen["smoothing_frames"] * int(round(EVAL_HOP_S * ar.HZ))
    pairs = [(g["label"], batch[e]) for g, e in zip(guesses, live_ends) if e in batch and e >= settle]
    agree = float(np.mean([a == b for a, b in pairs]))
    t0 = time.perf_counter()
    for _ in range(200):
        live.model.predict_proba(np.zeros((1, len(meta["feature_names"]))))
    per_guess_ms = (time.perf_counter() - t0) / 200 * 1000
    shown = path.relative_to(PKG) if path.is_relative_to(PKG) else path
    check = {"model_file": str(shown).replace("\\", "/"), "model_file_kb": round(path.stat().st_size / 1024),
             "trees": len(arrays.roots), "nodes": int(len(arrays.left)),
             "live_replay_session": info["session_id"], "live_replay_side": leg["side"],
             "live_vs_batch_agreement": agree, "compared_guesses": len(pairs),
             "forest_ms_per_guess": per_guess_ms}
    (reports / "live_check.json").write_text(json.dumps(check, indent=2))
    log(f"exported {check['model_file']} ({check['model_file_kb']} kB); live replay agrees with batch on "
        f"{agree:.1%} of {len(pairs)} guesses; forest {per_guess_ms:.1f} ms per guess")
    if agree < 0.999:
        raise SystemExit("LiveClassifier does not reproduce the batch guesses")


# ----------------------------------------------------------------------------- figures and files

def figures(lte, pred, p, reps, matrix, reports, chosen):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#999999", "axes.labelcolor": "#191919", "xtick.color": "#666666",
                         "ytick.color": "#666666", "axes.titleweight": "bold", "axes.titlesize": 11})

    # 1. Timeline: one test leg with all three exercises (signal, true label, live guess).
    start, chosen_leg = 0, None
    for info, leg in lte:
        n = len(leg["y"])
        if chosen_leg is None and set(EXERCISES) <= set(leg["y"].tolist()) and info["scenario_label"] == "moderate":
            chosen_leg = (info, leg, start, n)
        start += n
    info, leg, s0, n = chosen_leg or (lte[0][0], lte[0][1], 0, len(lte[0][1]["y"]))
    t = leg["ends"] / ar.HZ
    fig, axes = plt.subplots(3, 1, figsize=(11, 5.6), sharex=True, gridspec_kw={"height_ratios": [3, 0.6, 1.6]})
    tz = np.arange(len(leg["z"])) / ar.HZ
    for c, name, ls in zip(range(3), ["lateral", "central", "medial"], ["-", "--", ":"]):
        axes[0].plot(tz, leg["z"][:, c], color="#191919", lw=1.0, ls=ls, label=name)
    axes[0].set_ylabel("% change from R0")
    axes[0].legend(loc="upper right", frameon=False, ncol=3, fontsize=9)
    axes[0].set_title(f"Live guess on a held-out test recording ({info['session_id']}, {info['scenario_label']}, "
                      f"leg {leg['side']}): window {chosen['window_s']:g} s, new guess every 0.1 s")

    def band(ax, labels, title):
        for c in lw.CLASSES:
            on = labels == c
            if on.any():
                ax.fill_between(t, 0, 1, where=on, color=COLOURS[c], step="post", lw=0)
        ax.set_yticks([])
        ax.set_ylabel(title, rotation=0, ha="right", va="center")
    band(axes[1], leg["y"], "True")
    pl = p[s0:s0 + n]
    for c in lw.CLASSES:
        axes[2].plot(t, pl[:, lw.CLASSES.index(c)], color=COLOURS[c] if c != "none_detected" else "#888888", lw=2)
    axes[2].set_ylim(0, 1.02)
    axes[2].set_ylabel("Live probability")
    axes[2].set_xlabel("Time (s)")
    axes[2].legend(handles=[Patch(color=COLOURS[c], label=NAMES[c]) for c in lw.CLASSES], loc="upper center",
                   bbox_to_anchor=(0.5, -0.38), ncol=4, frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(reports / "fig_live_timeline.png", dpi=160)
    plt.close(fig)

    # 2. How often the live guess is right, by how far into the rep it is.
    fig, ax = plt.subplots(figsize=(7, 3.8))
    xs = np.arange(4)
    for e in EXERCISES:
        rows = [r for r in reps if r["exercise"] == e]
        ys = [np.nanmean([np.nan if r[f"right_{q}"] is None else r[f"right_{q}"] for r in rows]) for q in QUARTERS]
        ax.plot(xs, ys, marker="o", ms=7, lw=2, color=COLOURS[e], label=NAMES[e])
        ax.annotate(f"{ys[-1]:.0%}", (xs[-1], ys[-1]), xytext=(8, 0), textcoords="offset points", va="center",
                    fontsize=9, color="#191919")
    ax.set_xticks(xs, ["first quarter", "second quarter", "third quarter", "last quarter"])
    ax.set_ylim(0, 1.02)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_ylabel("Live guesses that are right")
    ax.set_xlabel("Part of the repetition")
    ax.set_title("Live guesses that are right, by part of the repetition (test, donor group P08)")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(reports / "fig_live_accuracy_by_rep_phase.png", dpi=160)
    plt.close(fig)

    # 3. Confusion matrix (row-normalised).
    fig, ax = plt.subplots(figsize=(6.2, 5))
    share = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    short = ["Heel slide", "Seated ext.", "Sit-to-stand", "None"]
    ax.set_xticks(range(4), short)
    ax.set_yticks(range(4), short)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{share[i, j]:.0%}\n({matrix[i, j]})", ha="center", va="center", fontsize=8.5,
                    color="white" if share[i, j] > 0.55 else "#191919")
    ax.set_xlabel("Live guess")
    ax.set_ylabel("True")
    ax.set_title("Live guesses on the test recordings")
    ax.spines[:].set_visible(False)
    fig.tight_layout()
    fig.savefig(reports / "fig_live_confusion.png", dpi=160)
    plt.close(fig)


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", encoding="utf-8", newline="") as handle:
        w = csv.DictWriter(handle, keys, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reports", type=Path, default=PKG / "reports" / "live_window")
    parser.add_argument("--build", type=Path, default=PKG / "build" / "live_window")
    parser.add_argument("--workers", type=int, default=max(1, int((os.cpu_count() or 2) * 0.85)))
    parser.add_argument("--quick", action="store_true", help="few sessions and trees, for a smoke test")
    args = parser.parse_args()
    if args.quick and args.reports == PKG / "reports" / "live_window":
        args.reports = PKG / "reports" / "live_window_quick"
    args.reports.mkdir(parents=True, exist_ok=True)
    n_trees = 8 if args.quick else N_TREES
    started = time.time()

    sessions = build_windows(args.workers, args.quick)
    chosen, tuning = tune(sessions, args.workers, n_trees)
    write_csv(args.reports / "tuning.csv", tuning)
    log(f"chosen on validation: {chosen}")
    result = test(sessions, chosen, n_trees, args.workers, args.reports, args.build)

    app = json.loads((PKG / "reports" / "app_model" / "summary.json").read_text())
    summary = {"chosen": chosen, "trees": n_trees, "max_depth": MAX_DEPTH, "train_hop_s": TRAIN_HOP_S,
               "eval_hop_s": EVAL_HOP_S, "feature_names": lw.FEATURE_NAMES, "feature_sets": {
                   k: [lw.FEATURE_NAMES[i] for i in v] for k, v in lw.FEATURE_SETS.items()},
               "test": result, "rep_level_model_for_comparison": app.get("test"),
               "minutes": round((time.time() - started) / 60, 1), "quick": args.quick}
    (args.reports / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    t = result
    log(f"TEST (P08, {t['sessions']} sessions, {t['guesses']} live guesses): macro-F1 {t['macro_f1']:.3f} "
        f"[{t['macro_f1_95ci'][0]:.3f}-{t['macro_f1_95ci'][1]:.3f}]")
    for name, value in t["baselines"].items():
        log(f"  {name}: {value:.3f}")
    r = t["reps"]
    log(f"  reps: right and holding before the rep ends in {r['reps_right_and_holding_before_rep_ends']:.0%}, "
        f"median {r['median_s_from_rep_start_to_right_and_holding']} s after the rep starts "
        f"(median rep {r['median_rep_duration_s']:.1f} s); majority vote per rep accuracy {r['rep_majority_vote_accuracy']:.2f}")
    log(f"done in {summary['minutes']} min -> {args.reports}")


if __name__ == "__main__":
    main()
