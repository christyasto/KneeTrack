"""Exercise memory for the two-knee live guess: tune on validation, test once (kneeml/live_both.ExerciseMemory).

    python scripts/run_live_memory.py      # about 3 min; needs build/live_both/live_both_model.npz (run_live_both.py)

The two-knee model answers "what is happening now", so its label drops to "no exercise" the moment a rep ends,
and the screen flickers between reps. A person is doing an exercise from its first rep to its last, pauses
included. This script:
  1. Rebuilds the validation (P07) and test (P08) two-knee recordings and the model's guesses (every 0.1 s).
  2. Scores against two truths:
       block: the exercise from the first rep of its block to the last (pauses between its reps included);
       rep:   the model's own training target (the exercise only while a rep is moving).
  3. Tunes ExerciseMemory on validation, block macro-F1: hold_factor (how long to keep the last exercise through
     a pause, x the last rep's duration) x boost (how much the remembered exercise is favoured).
  4. Tests the chosen setting and "no memory" once on P08: macro-F1 on both truths, pauses covered, how long
     the label lingers after a block ends and how long a new block takes to show.
  5. Writes the setting into the model file (meta "memory"), so LiveBoth uses it, and checks live == batch.

Outputs: reports/live_both/memory_*.csv, memory_summary.json, fig_live_memory_timeline.png.
"""
import json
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
import run_live_window as one  # noqa: E402

MODEL = PKG / "build" / "live_both" / "live_both_model.npz"
REPORTS = PKG / "reports" / "live_both"
FIRST_END = 299                     # the guesses run_live_both.py scored (from the 3 s mark, every 0.1 s)
HOLD_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
BOOST_GRID = (0.0, 0.5, 1.0, 2.0, 4.0)
log = one.log


def block_labels(labels):
    """Per sample: the exercise from the first to the last sample of its reps (each exercise is one block)."""
    labels = np.array(labels, dtype=object)
    block = np.where(np.isin(labels, ["rest", "transition", "walking"]), "none_detected", labels)
    for exercise in set(block) - {"none_detected"}:
        where = np.flatnonzero(labels == exercise)
        block[where[0]:where[-1] + 1] = exercise
    return block


def _session_job(job):
    split, info, reps = job
    model = lw.ForestArrays.load(MODEL)
    w, hop = model.meta["window_s"], int(round(model.meta["hop_s"] * ar.HZ))
    s = ar.stitch_together(reps, one.session_seed(info["session_id"]))
    ends = np.arange(FIRST_END, len(s["time"]), hop)
    X = lb.pair_features(*(lw.window_features(lw.prepare(s[side]["ohms"], s["time"]), ends, w) for side in "LR"))
    P = lw.smooth_probabilities(model.predict_proba(X), model.meta["smoothing_frames"])
    return {"split": split, "info": info, "ends": ends, "P": P, "rep": lw.window_labels(s["label"], ends),
            "block": block_labels(s["label"])[ends]}


def guesses(sessions, classes, hold_factor, boost):
    return [lb.apply_memory(r["P"], classes, hold_factor, boost)[0] for r in sessions]


def macro_f1(y, pred):
    return scratch.macro_f1(y, pred, lw.CLASSES)


def timings(sessions, shown, hop_s=0.1):
    """Per exercise block: seconds until the right label first shows, and how long it lingers after the block."""
    start_delay, linger, pause_cover = [], [], []
    for r, pred in zip(sessions, shown):
        block, rep = r["block"], r["rep"]
        for exercise in set(block) - {"none_detected"}:
            where = np.flatnonzero(block == exercise)
            a, b = where[0], where[-1]
            right = np.flatnonzero(pred[a:b + 1] == exercise)
            start_delay.append(right[0] * hop_s if len(right) else np.nan)
            k = b + 1
            while k < len(pred) and pred[k] == exercise:
                k += 1
            linger.append((k - b - 1) * hop_s)
            pause = (block[a:b + 1] == exercise) & (rep[a:b + 1] == "none_detected")
            if pause.any():
                pause_cover.append(float(np.mean(pred[a:b + 1][pause] == exercise)))
    return {"median_s_to_first_right_label_in_block": float(np.nanmedian(start_delay)),
            "median_s_label_lingers_after_block": float(np.median(linger)),
            "max_s_label_lingers_after_block": float(np.max(linger)),
            "share_of_pauses_between_reps_shown_as_the_exercise": float(np.mean(pause_cover))}


def main():
    started = time.time()
    model = lw.ForestArrays.load(MODEL)
    classes = model.classes
    jobs = [(split, info, reps) for split in ["validation", "test"] for info, reps in ar.heldout_sessions(split)]
    with ProcessPoolExecutor() as pool:
        sessions = list(pool.map(_session_job, jobs))
    val = [r for r in sessions if r["split"] == "validation"]
    test = [r for r in sessions if r["split"] == "test"]
    log(f"validation {len(val)} sessions, test {len(test)} sessions")

    rows = []
    yb = np.concatenate([r["block"] for r in val])
    for hold in HOLD_GRID:
        for boost in BOOST_GRID:
            f1 = macro_f1(yb, np.concatenate(guesses(val, classes, hold, boost)))
            rows.append({"hold_factor": hold, "boost": boost, "validation_block_macro_f1": f1})
            log(f"  hold {hold:3.1f} x last rep, boost {boost:3.1f}: validation block macro-F1 {f1:.3f}")
    one.write_csv(REPORTS / "memory_tuning.csv", rows)
    best = max(rows, key=lambda r: (round(r["validation_block_macro_f1"], 3), -r["hold_factor"], -r["boost"]))
    chosen = {"hold_factor": best["hold_factor"], "boost": best["boost"]}
    log(f"chosen on validation: {chosen}")

    # Test once: the chosen memory against no memory, on both truths.
    yb, yr = np.concatenate([r["block"] for r in test]), np.concatenate([r["rep"] for r in test])
    groups = np.concatenate([[r["info"]["session_id"]] * len(r["rep"]) for r in test])
    result, test_rows = {}, []
    for name, setting in [("no memory (model alone)", {"hold_factor": 0.0, "boost": 0.0}), ("with memory", chosen)]:
        shown = guesses(test, classes, **setting)
        pred = np.concatenate(shown)
        block_report = scratch.classification_report(yb, pred, lw.CLASSES)
        low, high = scratch.bootstrap_interval(yb, pred, groups, macro_f1)
        result[name] = {"setting": setting, "block_macro_f1": block_report["macro_f1"], "block_macro_f1_95ci": [low, high],
                        "rep_macro_f1": macro_f1(yr, pred), "block_per_class_f1":
                        {c: block_report[f"{c}_f1"] for c in lw.CLASSES}, **timings(test, shown)}
        test_rows.append({"set_up": name, **{k: v for k, v in result[name].items() if not isinstance(v, (dict, list))}})
        log(f"TEST {name}: block macro-F1 {block_report['macro_f1']:.3f} [{low:.3f}-{high:.3f}], "
            f"rep macro-F1 {result[name]['rep_macro_f1']:.3f}")
    one.write_csv(REPORTS / "memory_test.csv", test_rows)

    # Store the setting in the model file and check that LiveBoth (packets, both boards) matches the batch run.
    model.meta["memory"] = chosen
    model.save(MODEL)
    live = lb.LiveBoth(lw.ForestArrays.load(MODEL))
    info = test[0]["info"]
    s = ar.stitch_together({i["session_id"]: x for i, x in ar.heldout_sessions("test")}[info["session_id"]],
                           one.session_seed(info["session_id"]))
    out = []
    for k in range(0, len(s["time"]), 8):
        for leg, side in [("left", "L"), ("right", "R")]:
            out += live.push(leg, s["time"][k:k + 8], s[side]["ohms"][k:k + 8])
    # Live starts guessing at 1 s and batch at 3 s, so replay the batch with the live run's first guesses too.
    hop, n = int(round(model.meta["hop_s"] * ar.HZ)), int(round(model.meta["window_s"] * ar.HZ))
    first = max(n - 1, int(lw.CALIBRATION_S * ar.HZ))
    first += (-(first - (n - 1))) % hop
    ends = first + np.arange(len(out)) * hop
    X = lb.pair_features(*(lw.window_features(lw.prepare(s[side]["ohms"], s["time"]), ends, model.meta["window_s"])
                           for side in "LR"))
    batch = lb.apply_memory(lw.smooth_probabilities(model.predict_proba(X), model.meta["smoothing_frames"]),
                            classes, **chosen)[0]
    agree = float(np.mean([g["label"] == b for g, b in zip(out, batch)]))
    log(f"live replay (memory on) agrees with batch on {agree:.1%} of {len(out)} guesses")
    if agree < 0.999:
        raise SystemExit("LiveBoth with memory does not reproduce the batch guesses")

    figure(test, classes, chosen)
    summary = {"chosen_on_validation": chosen, "test": result, "live_vs_batch_agreement": agree,
               "compared_guesses": len(out), "minutes": round((time.time() - started) / 60, 1)}
    (REPORTS / "memory_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    log(f"done in {summary['minutes']} min; the setting is now in {MODEL.name}")


def figure(test, classes, chosen):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    r = next((x for x in test if x["info"]["scenario_label"] == "moderate"), test[0])
    t = r["ends"] / ar.HZ
    rows = [("Block (truth)", r["block"]), ("Rep (truth)", r["rep"]),
            ("Model alone", lb.apply_memory(r["P"], classes, 0.0, 0.0)[0]),
            ("With memory", lb.apply_memory(r["P"], classes, **chosen)[0])]
    fig, axes = plt.subplots(len(rows), 1, figsize=(12, 3.2), sharex=True)
    for ax, (title, labels) in zip(axes, rows):
        for c in lw.CLASSES:
            if np.any(labels == c):
                ax.fill_between(t, 0, 1, where=labels == c, color=one.COLOURS[c], step="post", lw=0)
        ax.set_yticks([])
        ax.set_ylabel(title, rotation=0, ha="right", va="center")
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
    axes[0].set_title(f"Exercise memory on a held-out test session ({r['info']['session_id']}): hold "
                      f"{chosen['hold_factor']:g} x last rep, boost {chosen['boost']:g}", fontsize=10, fontweight="bold")
    axes[-1].set_xlabel("Time (s)")
    axes[-1].legend(handles=[Patch(color=one.COLOURS[c], label=one.NAMES[c]) for c in lw.CLASSES],
                    loc="upper center", bbox_to_anchor=(0.5, -1.3), ncol=4, frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(REPORTS / "fig_live_memory_timeline.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
