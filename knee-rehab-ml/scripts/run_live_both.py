"""Live exercise guess from both knees (6 sensors): train and test the two-knee model (kneeml/live_both.py).

    python scripts/run_live_both.py              # full run, about 10 min on 16 CPU threads
    python scripts/run_live_both.py --quick      # smoke run: few sessions, few trees

Why: the per-knee live model (run_live_window.py) was trained on recordings whose two legs follow separate random
timelines (app_recordings.stitch_session), so it guesses each knee alone and the knees can disagree. Here:
  1. Every simulated V2.3 session is stitched with BOTH knees on one timeline (app_recordings.stitch_together):
     heel slide and knee extension with one knee while the other rests, sit-to-stand with both knees together,
     walking with the knees alternating. Same sessions and splits as before: 300 training (P01-P06),
     30 validation (P07), 30 test (P08). One true label per sample for the person.
  2. Each knee gives the 27 per-knee window features; pair_features joins them into 55 (active knee, other knee,
     movement ratio). Training windows every 0.5 s; validation and test every 0.1 s (the live rate).
  3. Tunes on validation only: window length (1, 2, 3 s) x forest leaf size, then smoothing.
     Compared against: always "none", softmax regression on the same features, and the per-knee live model with
     the page's two-knee rule (both knees exercising -> sit-to-stand), if build/live_window/ has it.
  4. Refits the chosen forest and tests it once on P08.
  5. Exports build/live_both/live_both_model.npz and checks that LiveBoth, fed 8-sample packets from the two
     knees in turn, gives the same guesses as the batch evaluation. That test session is also written as
     build/live_both/replay_both_knees_<session>.csv, for the web page's Replay button.

Outputs: reports/live_both/ (tables, figures, summary.json); build/live_both/ (model file, git-ignored).
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parents[1]
for path in (PKG / "src", PKG / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from kneeml import app_recordings as ar  # noqa: E402
from kneeml import live_both as lb  # noqa: E402
from kneeml import live_window as lw  # noqa: E402
from kneeml import scratch  # noqa: E402
import run_live_window as one  # noqa: E402  (shared helpers: forest, probabilities, seeds, CSV writer)

WINDOWS_S = (1.0, 2.0, 3.0)
FIRST_END = int(max(WINDOWS_S) * ar.HZ) - 1   # every window length is scored on the same guesses
LEAF_GRID = (5, 20)
SMOOTHING_GRID = (1, 3, 5, 10)
STABLE_FRAMES = 5                              # "right and holds" = right for 0.5 s in a row
CLASSES = np.array(lw.CLASSES)
log = one.log


# ----------------------------------------------------------------------------- 1-2. recordings -> windows

def _windows_job(job):
    info, reps = job
    s = ar.stitch_together(reps, one.session_seed(info["session_id"]))
    hop = int(round((one.TRAIN_HOP_S if info["split"] == "train" else one.EVAL_HOP_S) * ar.HZ))
    ends = np.arange(FIRST_END, len(s["time"]), hop)
    prep = {side: lw.prepare(s[side]["ohms"], s["time"]) for side in "LR"}
    knees = {w: {side: lw.window_features(prep[side], ends, w) for side in "LR"} for w in WINDOWS_S}
    rec = {"ends": ends, "y": lw.window_labels(s["label"], ends),
           "X": {w: lb.pair_features(knees[w]["L"], knees[w]["R"]) for w in WINDOWS_S}}
    if info["split"] != "train":
        rec["knees"] = knees                                   # for the per-knee comparison
        rec["label"] = np.array(s["label"], dtype=object)
        rec["rep_id"] = np.array(s["rep_id"], dtype=object)
    return info, rec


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
        recs = [r for i, r in sessions if i["split"] == split]
        log(f"{split}: {len(recs)} sessions, {sum(len(r['y']) for r in recs)} windows")
    return sessions


def stack(sessions, split, window_s):
    recs = [(info, r) for info, r in sessions if info["split"] == split]
    return (np.vstack([r["X"][window_s] for _, r in recs]), np.concatenate([r["y"] for _, r in recs]),
            np.array([info["session_id"] for info, r in recs for _ in r["y"]]), recs)


def smooth(p, recs, frames):
    """Average guesses within each recording only."""
    out, start = np.empty_like(p), 0
    for _, r in recs:
        n = len(r["y"])
        out[start:start + n] = lw.smooth_probabilities(p[start:start + n], frames)
        start += n
    return out


def macro_f1(y, pred):
    return scratch.macro_f1(y, pred, lw.CLASSES)


# ----------------------------------------------------------------------------- 3. tuning

def _fit_job(job):
    window_s, leaf, n_trees, Xtr, ytr, Xva = job
    model = one.forest(leaf, n_trees).fit(Xtr, ytr)
    return window_s, leaf, one.probabilities(model, Xva)


def tune(sessions, workers, n_trees):
    data = {w: (*stack(sessions, "train", w)[:2], *stack(sessions, "validation", w)) for w in WINDOWS_S}
    jobs = [(w, leaf, n_trees, data[w][0], data[w][1], data[w][2]) for w in WINDOWS_S for leaf in LEAF_GRID]
    log(f"tuning {len(jobs)} forests ({n_trees} trees each)")
    with ProcessPoolExecutor(min(workers, len(jobs))) as pool:
        results = list(pool.map(_fit_job, jobs))
    rows, probs = [], {}
    for w, leaf, p in results:
        f1 = macro_f1(data[w][3], CLASSES[p.argmax(1)])
        probs[(w, leaf)] = p
        rows.append({"model": "random_forest", "window_s": w, "min_samples_leaf": leaf, "smoothing_frames": 1,
                     "validation_macro_f1": f1})
        log(f"  forest W={w}s leaf={leaf:2d}: validation macro-F1 {f1:.3f}")
    best = max(rows, key=lambda r: r["validation_macro_f1"])
    w, leaf = best["window_s"], best["min_samples_leaf"]
    yva, recs = data[w][3], data[w][5]
    smoothing_rows = []
    for frames in SMOOTHING_GRID:
        f1 = macro_f1(yva, CLASSES[smooth(probs[(w, leaf)], recs, frames).argmax(1)])
        smoothing_rows.append({"model": "random_forest (smoothing step)", "window_s": w, "min_samples_leaf": leaf,
                               "smoothing_frames": frames, "validation_macro_f1": f1})
        log(f"  smoothing {frames:2d} guesses ({frames * one.EVAL_HOP_S:.1f} s): validation macro-F1 {f1:.3f}")
    rows += smoothing_rows
    pick = max(smoothing_rows, key=lambda r: (round(r["validation_macro_f1"], 3), -r["smoothing_frames"]))
    Xtr, ytr, Xva = data[w][0], data[w][1], data[w][2]
    rows.append({"model": "softmax_regression", "window_s": w,
                 "validation_macro_f1": macro_f1(yva, scratch.SoftmaxRegression().fit(Xtr, ytr).predict(Xva))})
    rows.append({"model": "majority (always none)", "validation_macro_f1":
                 macro_f1(yva, scratch.MajorityClass().fit(Xtr, ytr).predict(Xva))})
    return {"window_s": w, "min_samples_leaf": leaf, "smoothing_frames": pick["smoothing_frames"],
            "validation_macro_f1": pick["validation_macro_f1"]}, rows


# ----------------------------------------------------------------------------- 4. test

def per_knee_rule(recs, path):
    """The earlier set-up: the per-knee live model on each knee, joined by the page's rule."""
    if not path.is_file():
        return None
    model = lw.ForestArrays.load(path)
    w, columns = model.meta["window_s"], lw.FEATURE_SETS[model.meta["feature_set"]]
    if w not in WINDOWS_S:
        return None
    out = []
    for _, r in recs:
        guess = {side: lw.smooth_probabilities(model.predict_proba(r["knees"][w][side][:, columns]),
                                               model.meta["smoothing_frames"]) for side in "LR"}
        labels = {side: np.array(model.classes)[g.argmax(1)] for side, g in guess.items()}
        moving = {side: labels[side] != "none_detected" for side in "LR"}
        out.append(np.where(moving["L"] & moving["R"], "sit_to_stand",
                            np.where(moving["L"], labels["L"], np.where(moving["R"], labels["R"], "none_detected"))))
    return np.concatenate(out)


def rep_table(recs, pred):
    """One row per true rep (both knees together for sit-to-stand): how quickly and steadily the guess got it."""
    rows, start = [], 0
    for info, r in recs:
        n = len(r["y"])
        p, ends = pred[start:start + n], r["ends"]
        start += n
        for rep in sorted(set(r["rep_id"].tolist()) - {""}):
            where = np.flatnonzero(r["rep_id"] == rep)
            a, b = where[0], where[-1]
            inside = (ends >= a) & (ends <= b)
            if not inside.any():
                continue
            truth, right = r["label"][a], p[inside] == r["label"][a]
            run, first = 0, None
            for k, ok in enumerate(right):
                run = run + 1 if ok else 0
                if run == STABLE_FRAMES:
                    first = k - STABLE_FRAMES + 1
                    break
            values, counts = np.unique(p[inside], return_counts=True)
            rows.append({"session_id": info["session_id"], "severity": info["scenario_label"], "rep_id": rep,
                         "exercise": truth, "duration_s": (b - a + 1) / ar.HZ, "share_right": float(right.mean()),
                         "first_stable_right_s": None if first is None else float((ends[inside][first] - a) / ar.HZ),
                         "majority_guess": str(values[counts.argmax()])})
    return rows


def rep_summary(rows):
    stable = [r["first_stable_right_s"] for r in rows if r["first_stable_right_s"] is not None]
    return {"reps": len(rows), "share_of_guesses_right_during_rep": float(np.mean([r["share_right"] for r in rows])),
            "reps_right_and_holding_before_rep_ends": len(stable) / len(rows),
            "median_s_from_rep_start_to_right_and_holding": float(np.median(stable)) if stable else None,
            "rep_majority_vote_accuracy": float(np.mean([r["majority_guess"] == r["exercise"] for r in rows]))}


def test(sessions, chosen, n_trees, reports, build):
    w = chosen["window_s"]
    Xtr, ytr, _, _ = stack(sessions, "train", w)
    Xte, yte, gte, recs = stack(sessions, "test", w)
    model = one.forest(chosen["min_samples_leaf"], n_trees).fit(Xtr, ytr)
    p = smooth(one.probabilities(model, Xte), recs, chosen["smoothing_frames"])
    pred = CLASSES[p.argmax(1)]
    report = scratch.classification_report(yte, pred, lw.CLASSES)
    low, high = scratch.bootstrap_interval(yte, pred, gte, macro_f1)

    softmax = scratch.SoftmaxRegression().fit(Xtr, ytr)
    baselines = {"majority (always none)": macro_f1(yte, np.full(len(yte), "none_detected")),
                 "softmax regression (same features, same smoothing)": macro_f1(
                     yte, CLASSES[smooth(one.probabilities(softmax, Xte), recs, chosen["smoothing_frames"]).argmax(1)])}
    rule = per_knee_rule(recs, PKG / "build" / "live_window" / "live_window_model.npz")
    if rule is not None:
        baselines["per-knee live model + two-knee rule (earlier set-up)"] = macro_f1(yte, rule)

    reps = rep_table(recs, pred)
    one.write_csv(reports / "test_reps.csv", reps)
    one.write_csv(reports / "test_per_class.csv", [
        {"class": c, "precision": report[f"{c}_precision"], "recall": report[f"{c}_recall"], "f1": report[f"{c}_f1"],
         "support": int(np.sum(yte == c))} for c in lw.CLASSES])
    matrix = scratch.confusion_matrix(yte, pred, lw.CLASSES)
    one.write_csv(reports / "test_confusion.csv", [{"true": c, **dict(zip(lw.CLASSES, map(int, row)))}
                                                   for c, row in zip(lw.CLASSES, matrix)])
    by_exercise = [{"exercise": e, **rep_summary([r for r in reps if r["exercise"] == e])} for e in one.EXERCISES]
    one.write_csv(reports / "test_by_exercise.csv", by_exercise)
    figures(recs, pred, matrix, reports, chosen)
    export_and_check(model, chosen, recs, pred, build, reports)
    return {"guesses": int(len(yte)), "sessions": int(len(set(gte))), "per_guess": report,
            "macro_f1": report["macro_f1"], "macro_f1_95ci": [low, high], "baselines": baselines,
            "reps": rep_summary(reps), "by_exercise": by_exercise}


# ----------------------------------------------------------------------------- 5. export + live check

def export_and_check(model, chosen, recs, pred, build, reports):
    meta = {**chosen, "hop_s": one.EVAL_HOP_S, "feature_names": lb.PAIR_NAMES, "classes": lw.CLASSES,
            "knees": 2, "trained_on": "V2.3 simulated cohort, 300 training sessions (P01-P06), both knees on one timeline",
            "random_state": one.RANDOM_STATE}
    arrays = lw.ForestArrays.from_forest(model, meta)
    build.mkdir(parents=True, exist_ok=True)
    path = build / "live_both_model.npz"
    arrays.save(path)
    live = lb.LiveBoth(lw.ForestArrays.load(path))

    # Replay one test session: 8-sample packets, the two knees in turn, as two Bluetooth boards would send them.
    info, r = recs[0]
    reps = {i["session_id"]: x for i, x in ar.heldout_sessions("test")}[info["session_id"]]
    s = ar.stitch_together(reps, one.session_seed(info["session_id"]))
    # The same held-out session as a replay file for the web page (Live brace > Replay), both knees in step.
    ar.write_static4ml(build / f"replay_both_knees_{info['session_id']}.csv",
                       {side: {"time": s["time"], "ohms": s[side]["ohms"]} for side in "LR"})
    guesses = []
    for k in range(0, len(s["time"]), 8):
        for leg, side in [("left", "L"), ("right", "R")]:
            guesses += live.push(leg, s["time"][k:k + 8], s[side]["ohms"][k:k + 8])
    hop, n = int(round(one.EVAL_HOP_S * ar.HZ)), int(round(chosen["window_s"] * ar.HZ))
    first = max(n - 1, int(lw.CALIBRATION_S * ar.HZ))
    first += (-(first - (n - 1))) % hop                       # the same grid as LegStream
    live_ends = first + np.arange(len(guesses)) * hop
    batch = dict(zip(r["ends"].tolist(), pred[:len(r["y"])].tolist()))
    settle = FIRST_END + chosen["smoothing_frames"] * int(round(one.EVAL_HOP_S * ar.HZ))
    pairs = [(g["label"], batch[e]) for g, e in zip(guesses, live_ends) if e in batch and e >= settle]
    agree = float(np.mean([a == b for a, b in pairs])) if pairs else 0.0
    t0 = time.perf_counter()
    for _ in range(200):
        live.model.predict_proba(np.zeros((1, len(lb.PAIR_NAMES))))
    per_guess_ms = (time.perf_counter() - t0) / 200 * 1000
    check = {"model_file": "build/live_both/live_both_model.npz", "model_file_kb": round(path.stat().st_size / 1024),
             "trees": len(arrays.roots), "nodes": int(len(arrays.left)), "live_replay_session": info["session_id"],
             "live_vs_batch_agreement": agree, "compared_guesses": len(pairs), "forest_ms_per_guess": per_guess_ms}
    (reports / "live_check.json").write_text(json.dumps(check, indent=2))
    log(f"exported {check['model_file']} ({check['model_file_kb']} kB); live replay agrees with batch on "
        f"{agree:.1%} of {len(pairs)} guesses; forest {per_guess_ms:.1f} ms per guess")
    if agree < 0.999:
        raise SystemExit("LiveBoth does not reproduce the batch guesses")


# ----------------------------------------------------------------------------- figures

def figures(recs, pred, matrix, reports, chosen):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    # 1. Timeline: one test session, both knees, the true label and the live guess.
    info, r = next(((i, x) for i, x in recs if i["scenario_label"] == "moderate"), recs[0])
    start = sum(len(x["y"]) for i, x in recs[:[i for i, _ in recs].index(info)])
    s = ar.stitch_together({i["session_id"]: x for i, x in ar.heldout_sessions("test")}[info["session_id"]],
                           one.session_seed(info["session_id"]))
    t, tz = r["ends"] / ar.HZ, s["time"]
    fig, axes = plt.subplots(4, 1, figsize=(12, 6.2), sharex=True, gridspec_kw={"height_ratios": [2, 2, 0.5, 0.5]})
    for ax, side, name in [(axes[0], "L", "Left knee"), (axes[1], "R", "Right knee")]:
        z = 100 * (s[side]["ohms"] / np.median(s[side]["ohms"][:100], axis=0) - 1)
        for c, ls in zip(range(3), ["-", "--", ":"]):
            ax.plot(tz, z[:, c], color="#191919", lw=0.8, ls=ls)
        ax.set_ylabel(f"{name}\n% change")
    axes[0].set_title(f"Two-knee live guess on a held-out test session ({info['session_id']}, {info['scenario_label']})")
    for ax, labels, title in [(axes[2], r["y"], "True"), (axes[3], pred[start:start + len(r["y"])], "Live guess")]:
        for c in lw.CLASSES:
            if np.any(labels == c):
                ax.fill_between(t, 0, 1, where=labels == c, color=one.COLOURS[c], step="post", lw=0)
        ax.set_yticks([])
        ax.set_ylabel(title, rotation=0, ha="right", va="center")
    axes[3].set_xlabel("Time (s)")
    axes[3].legend(handles=[Patch(color=one.COLOURS[c], label=one.NAMES[c]) for c in lw.CLASSES],
                   loc="upper center", bbox_to_anchor=(0.5, -0.9), ncol=4, frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(reports / "fig_live_both_timeline.png", dpi=160)
    plt.close(fig)

    # 2. Confusion matrix (row-normalised).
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
    ax.set_xlabel("Live guess (both knees)")
    ax.set_ylabel("True")
    ax.set_title("Two-knee live guesses on the test sessions")
    ax.spines[:].set_visible(False)
    fig.tight_layout()
    fig.savefig(reports / "fig_live_both_confusion.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reports", type=Path, default=PKG / "reports" / "live_both")
    parser.add_argument("--build", type=Path, default=PKG / "build" / "live_both")
    parser.add_argument("--workers", type=int, default=max(1, int((os.cpu_count() or 2) * 0.85)))
    parser.add_argument("--quick", action="store_true", help="few sessions and trees, for a smoke test")
    args = parser.parse_args()
    if args.quick and args.reports == PKG / "reports" / "live_both":
        args.reports = PKG / "reports" / "live_both_quick"
    args.reports.mkdir(parents=True, exist_ok=True)
    n_trees = 8 if args.quick else one.N_TREES
    started = time.time()

    sessions = build_windows(args.workers, args.quick)
    chosen, tuning = tune(sessions, args.workers, n_trees)
    one.write_csv(args.reports / "tuning.csv", tuning)
    log(f"chosen on validation: {chosen}")
    result = test(sessions, chosen, n_trees, args.reports, args.build)
    summary = {"chosen": chosen, "trees": n_trees, "max_depth": one.MAX_DEPTH, "train_hop_s": one.TRAIN_HOP_S,
               "eval_hop_s": one.EVAL_HOP_S, "feature_names": lb.PAIR_NAMES, "test": result,
               "minutes": round((time.time() - started) / 60, 1), "quick": args.quick}
    (args.reports / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    log(f"TEST (P08, {result['sessions']} sessions, {result['guesses']} live guesses): macro-F1 "
        f"{result['macro_f1']:.3f} [{result['macro_f1_95ci'][0]:.3f}-{result['macro_f1_95ci'][1]:.3f}]")
    for name, value in result["baselines"].items():
        log(f"  {name}: {value:.3f}")
    r = result["reps"]
    log(f"  reps: right and holding before the rep ends in {r['reps_right_and_holding_before_rep_ends']:.0%}, "
        f"median {r['median_s_from_rep_start_to_right_and_holding']} s after the rep starts; "
        f"majority vote per rep accuracy {r['rep_majority_vote_accuracy']:.2f}")
    log(f"done in {summary['minutes']} min -> {args.reports}")


if __name__ == "__main__":
    main()
