"""Live two-knee model trained on REAL brace recordings, tested on sessions and people it has not seen.

    python scripts/run_live_real.py              # about 5 min
    python scripts/run_live_real.py --splits     # only: random activity pieces vs leave one session out (1 min)

Two sources, both with the two knees in one file (the upload format):
  - Live sessions: DATA/RealBrace_live/*.csv (git-ignored), made with Live brace > Download recording. The exercise
    order is in the file name, e.g. "... HSL-HSR-KEL-KER-STS-W.csv": HS = heel slide, KE = seated knee extension,
    L/R = which knee, STS = sit-to-stand, W = walking.
  - Study sessions: to_be_deleted_superseded/DATA/Static4ML/ (13 Nov user test; participants 001-008, 16 recordings).
    Always sit-to-stand (5 reps) -> knee extension (one leg, then the other) -> heel slide lying -> walk. The task
    windows come from the thigh and shin IMUs (static_tasks.py, listed in USER_TESTS_CONTEXT.md section 4).
Walking, pauses and position changes are all none_detected.

  1. Parts: each recording's movement is cut into blocks at pauses (both knees still for 0.5 s). Live sessions: the
     blocks are matched in order to the file name (a one-knee exercise needs a block where that knee does most of the
     moving; sit-to-stand and walking a long block with both knees); blocks that fit nothing are none_detected, and a
     session that does not fit its name is left out. Study sessions: blocks inside a task window get that task.
  2. Windows exactly as live: lost samples filled as live.js does, LegStream per knee (1 s window, every 0.1 s), from
     the first second where both knees are still (the page's calibration), pair_features -> 55 features.
     A window's truth is the part its last sample falls in.
  3. Leave one person out: a forest (as the simulated model: 40 trees, leaf 5) trained on everyone else, scored on the
     person left out, next to the simulation model. The live sessions are scored as their own row; they come from
     one of the participants, so that person's study sessions are left out of training with them (and vice versa).
  4. The live sessions with several exercises, one left out at a time: trained on the other live sessions only (single-
     exercise ones such as "STS10" included), and with the study sessions added. Plus a learning curve over the
     number of mixed live training sessions.
  5. Exercise memory (hold through pauses, lean to the last exercise): tuned on the participants' study sessions,
     guessed by models that never saw that person; checked on the live sessions. The exported model (for the demo,
     worn by the person of the live sessions) takes the setting that is best on the live sessions instead.
  6. Exports a forest trained on every session to build/live_real/live_both_model.npz (not installed).

Scores are macro-F1 over the four classes, per 0.1 s guess. "Shown" applies the exercise memory chosen in step 5.
Outputs: reports/live_real/ (scores only, no signals); build/live_real/ (parts, check figures, model; git-ignored).
"""
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parents[1]
for path in (PKG / "src", PKG / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from kneeml import live_both as lb  # noqa: E402
from kneeml import live_window as lw  # noqa: E402
from kneeml import scratch  # noqa: E402
import check_real_recording as real  # noqa: E402  (read, even_samples: the same as live.js)
import run_live_window as one  # noqa: E402

LIVE_DATA = PKG.parent / "DATA" / "RealBrace_live"
STUDY_DATA = PKG.parent / "to_be_deleted_superseded" / "DATA" / "Static4ML"
SIM_MODEL = PKG / "build" / "live_both" / "live_both_model.npz"
REPORTS, BUILD = PKG / "reports" / "live_real", PKG / "build" / "live_real"
WINDOW_S, HOP_S, LEAF, HZ = 1.0, 0.1, 5, 100
CLASSES = np.array(lw.CLASSES)
CODES = {"HS": "heel_slide", "KE": "seated_knee_extension", "STS": "sit_to_stand", "W": "none_detected"}
MOVING = 1.5           # summed |change| per sample (% of R0, 0.5 s average), both knees, above which they are moving
# Study task windows, seconds from the left board's first sample: sit-to-stand, knee extension, heel slide.
STUDY_TASKS = {
    "static 001 1 KB1": ((5, 31), (31, 74), (81, 125)), "static 001 2 KB1": ((1, 20), (20, 54), (65, 93)),
    "static 001 3 KB2": ((0, 16), (16, 44), (51, 80)), "static 001 4 kb1": ((1, 18), (18, 51), (58, 86)),
    "static 001 5 kb1": ((1, 17), (17, 38), (44, 68)), "static 001 6 kb1": ((0, 13), (13, 35), (41, 66)),
    "static 002 1 KB1": ((2, 22), (22, 52), (61, 110)), "static 002 2 kb2": ((1, 20), (20, 51), (62, 92)),
    "static 002 3 kb2": ((2, 18), (18, 39), (47, 70)), "static 002 4 kb2": ((1, 15), (15, 36), (43, 66)),
    "static 003 1 KB2": ((2, 25), (25, 60), (67, 111)), "static 004 1 KB2": ((2, 22), (22, 53), (69, 112)),
    "static 005 1 KB1": ((2, 24), (24, 60), (67, 114)), "static 006 1 KB2": ((4, 30), (30, 75), (83, 138)),
    "static 007 1 KB1": ((2, 24), (24, 59), (69, 113)), "static 008 1 KB1": ((1, 24), (24, 59), (66, 110)),
}
log = one.log


# ----------------------------------------------------------------------------- 1. recordings and their parts

def load(path):
    """Each knee's samples with lost ones filled (as live.js), time in seconds from that board's first sample."""
    out = {}
    for leg, (t, ohms) in real.read(path).items():
        t, ohms = real.even_samples(t, ohms)
        out[leg] = (t - t[0], ohms)
    return out


def movement(ohms):
    z = 100 * (ohms / np.median(ohms[:HZ], axis=0) - 1)
    return np.convolve(np.r_[0, np.abs(np.diff(z, axis=0)).sum(1)], np.ones(50) / 50, "same")


def both_movements(knees):
    n = min(len(knees["left"][1]), len(knees["right"][1]))
    return movement(knees["left"][1])[:n], movement(knees["right"][1])[:n]


def runs(mask, bridge_s=0.5, min_s=1.5):
    """(start, end) sample ranges where mask is True; gaps under bridge_s are bridged, runs under min_s dropped."""
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    out = []
    for a, b in zip(edges[::2], edges[1::2]):
        if out and a - out[-1][1] < bridge_s * HZ:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return [(a, b) for a, b in out if b - a >= min_s * HZ]


def blocks(knees):
    """[(start_s, end_s, left movement, right movement)] of movement, pauses of 0.5 s or more between them."""
    ml, mr = both_movements(knees)
    return [(a / HZ, b / HZ, ml[a:b].mean(), mr[a:b].mean()) for a, b in runs(ml + mr > MOVING)]


def fits(code, a, b, l, r):
    ratio = min(l, r) / max(l, r)
    if code in ("STS", "W"):
        return ratio >= 0.6 and b - a >= 8
    return ratio < 0.6 and b - a >= 6 and code[-1] == ("L" if l > r else "R")


def live_parts(path, knees):
    """[(start_s, end_s, label)] matched to the order in the file name, or None if the blocks do not fit it."""
    # A rep count after the code (e.g. STS10) is allowed and ignored: the blocks show the reps.
    todo, found = [re.sub(r"\d+$", "", c.upper()) for c in path.stem.split(" ")[-1].split("-")], []
    for a, b, l, r in blocks(knees):
        if todo and fits(todo[0], a, b, l, r):
            code = todo.pop(0)
            found.append((a, b, CODES[code if code in CODES else code[:-1]]))
    return found if not todo else None


def study_parts(path, knees):
    """Inside each task window: the moments of movement; for the one-knee tasks only where one knee does most of it
    (2 s average), so sitting down or getting onto the floor at a window's edge stays none_detected."""
    ml, mr = both_movements(knees)
    sl, sr = (np.convolve(m, np.ones(2 * HZ) / (2 * HZ), "same") for m in (ml, mr))
    one_knee = np.minimum(sl, sr) / np.maximum(np.maximum(sl, sr), 1e-9) < 0.6
    t = np.arange(len(ml)) / HZ
    found = []
    for label, (wa, wb) in zip(["sit_to_stand", "seated_knee_extension", "heel_slide"], STUDY_TASKS[path.stem]):
        mask = (ml + mr > MOVING) & (t >= wa) & (t <= wb)
        if label != "sit_to_stand":
            mask &= one_knee
        found += [(a / HZ, b / HZ, label) for a, b in runs(mask, min_s=2.0)]
    return found


# ----------------------------------------------------------------------------- 2. windows as live

def still_start(knees):
    """First time (s, every 0.5 s) at which both knees are still for a second: where the page's calibration passes."""
    for start in np.arange(0, 20, 0.5):
        cv = [o[(t >= start) & (t <= start + lw.CALIBRATION_S)] for t, o in knees.values()]
        if all(len(c) and np.all(c.std(0) / c.mean(0) <= lw.CALIBRATION_MAX_CV) for c in cv):
            return start
    return None


def windows(knees, found):
    start = still_start(knees)
    if start is None:
        return None
    feats, times = {}, {}
    for leg, (t, ohms) in knees.items():
        keep = t >= start
        t, ohms = t[keep], ohms[keep]
        stream, out = lw.LegStream(WINDOW_S, HOP_S), []
        for k in range(0, len(t), 8):                     # 8-sample packets, as the board sends them
            out.append(stream.push(t[k:k + 8], ohms[k:k + 8]))
        feats[leg], times[leg] = np.vstack([F for F, _ in out]), np.array([x for _, ts in out for x in ts])
    n = min(len(feats["left"]), len(feats["right"]))
    t = times["left"][:n]
    y = np.full(n, "none_detected", dtype=object)
    for a, b, label in found:
        y[(t >= a) & (t <= b)] = label
    return lb.pair_features(feats["left"][:n], feats["right"][:n]), y.astype(str), start


def sessions():
    """Every usable session: name, source (live / study), person, brace, labelled parts, windows.
    The live sessions' person is read from DATA/RealBrace_live/PERSON (git-ignored), so a person's live and study
    sessions are held out together; reports show the live sessions as "live", never as that person."""
    person_file = LIVE_DATA / "PERSON"
    live_person = person_file.read_text().strip() if person_file.exists() else "live"
    out, rows = [], []
    for i, f in enumerate(sorted(LIVE_DATA.glob("*.csv")), 1):
        knees = load(f)
        found = live_parts(f, knees)
        name = f"live{i:02d}"                    # the file names carry the recording time; keep them out of reports
        if found is None:
            log(f"{name} {f.stem.split(' ')[-1]}: movement blocks do not fit the order in the name -> left out")
            continue
        # Scored only if it has all three exercises; the others (e.g. "W-STS10") only add training data.
        mixed = {label for _, _, label in found} >= {"heel_slide", "seated_knee_extension", "sit_to_stand"}
        out.append({"name": name, "source": "live", "person": live_person, "brace": "", "found": found,
                    "knees": knees, "file": f, "mixed": mixed})
    for f in sorted(STUDY_DATA.glob("static *.csv")):
        _, person, take, brace = f.stem.split(" ")
        knees = load(f)
        out.append({"name": f"p{person}_{take}", "source": "study", "person": person, "brace": brace.upper(), "knees": knees,
                    "found": study_parts(f, knees), "file": f})
    kept = []
    for s in out:
        w = windows(s["knees"], s["found"])
        if w is None:
            log(f"{s['name']}: no still second in the first 20 s -> left out")
            continue
        s["X"], s["y"], start = w
        kept.append(s)
        rows += [{"session": s["name"], "start_s": round(a, 2), "end_s": round(b, 2),
                  "label": label} for a, b, label in s["found"]]
        log(f"{s['name']}: {len(s['found'])} parts, {len(s['y'])} guesses, calibrated at {start:.1f} s; "
            + ", ".join(f"{c} {np.mean(s['y'] == c):.0%}" for c in CLASSES))
    BUILD.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    one.write_csv(BUILD / "parts.csv", rows)
    return kept


def check_figure(group, path):
    """Both knees' movement with the labelled parts shaded, one row per session (to check the labels by eye)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colours = {"heel_slide": "#257de0", "seated_knee_extension": "#f47230", "sit_to_stand": "#00b894"}
    fig, axes = plt.subplots(len(group), 1, figsize=(16, 1.3 * len(group)), squeeze=False)
    for ax, s in zip(axes[:, 0], group):
        for leg, colour in [("left", "#191919"), ("right", "#888888")]:
            t, ohms = s["knees"][leg]
            ax.plot(t, movement(ohms), color=colour, lw=0.6)
        for a, b, label in s["found"]:
            if label in colours:
                ax.axvspan(a, b, color=colours[label], alpha=0.35, lw=0)
        ax.set_ylabel(s["name"], rotation=0, ha="right", va="center")
        ax.set_yticks([])
    axes[-1, 0].set_xlabel("s from the left board's first sample   (blue heel slide, orange knee extension, "
                           "green sit-to-stand; black left knee, grey right knee)")
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


# ----------------------------------------------------------------------------- 3-4. evaluation

def macro_f1(y, pred):
    return scratch.macro_f1(y, pred, lw.CLASSES)


def _fit_job(job):
    train, X_test = job
    model = one.forest(LEAF, one.N_TREES).fit(np.vstack([s["X"] for s in train]), np.concatenate([s["y"] for s in train]))
    return one.probabilities(model, X_test)


def fit_all(jobs):
    """jobs: [(training sessions, test X)] -> class probabilities for each, in parallel."""
    with ProcessPoolExecutor() as pool:
        return list(pool.map(_fit_job, jobs))


def score_row(name, test, p, memory, sim):
    y = np.concatenate([s["y"] for s in test])
    X = np.vstack([s["X"] for s in test])
    pred = CLASSES[p.argmax(1)]
    shown = np.concatenate([lb.apply_memory(p[a:b], lw.CLASSES, **memory)[0] for a, b in bounds(test)])
    return {"test": name, "sessions": len(test), "guesses": len(y),
            "simulation_model": macro_f1(y, CLASSES[sim.predict_proba(X).argmax(1)]),
            "real_model": macro_f1(y, pred), "real_model_shown": macro_f1(y, shown),
            **{f"right_{c}": float(np.mean(pred[y == c] == c)) for c in lw.CLASSES}}


def bounds(test):
    ends = np.cumsum([len(s["y"]) for s in test])
    return list(zip(np.r_[0, ends[:-1]], ends))


def show(rows, title):
    log(title)
    for r in rows:
        log(f"  {r['test']:8s} simulation {r['simulation_model']:.3f}   real {r['real_model']:.3f} "
            f"(shown {r['real_model_shown']:.3f})   right: "
            + "  ".join(f"{c.split('_')[-1] if c != 'right_none_detected' else 'none'} {r[c]:.0%}"
                        for c in r if c.startswith("right_")))


def leave_one_person_out(data):
    """[(group, test sessions, probabilities)]. Groups: each participant's study sessions, and the live sessions.
    Training leaves out every session of the people in the test group (live sessions and their person's study
    sessions go out together)."""
    def group(s):
        return "live" if s["source"] == "live" else s["person"]
    groups = sorted({group(s) for s in data})
    tests = {g: [s for s in data if group(s) == g] for g in groups}
    jobs = [([s for s in data if s["person"] not in {t["person"] for t in tests[g]}], np.vstack([t["X"] for t in tests[g]]))
            for g in groups]
    return [(g, tests[g], p) for g, p in zip(groups, fit_all(jobs))]


def leave_one_live_session_out(data):
    """[(training, held-out live session, probabilities)] for training on the other live sessions only, on those plus
    every study session, and on k of the other live sessions (learning curve, at most 5 subsets per k)."""
    live = [s for s in data if s["source"] == "live"]
    study = [s for s in data if s["source"] == "study"]
    jobs, keys = [], []
    for s in [x for x in live if x["mixed"]]:            # scored only on sessions with several exercises
        others = [x for x in live if x is not s]
        jobs += [(others, s["X"]), (others + study, s["X"])]
        keys += [("live only", s), ("live + study", s)]
        mixed_others = [x for x in others if x["mixed"]]
        for k in range(1, len(mixed_others)):
            for subset in list(combinations(mixed_others, k))[:5]:
                jobs.append((list(subset), s["X"]))
                keys.append((k, s))
    log(f"live sessions: fitting {len(jobs)} forests")
    return [(key, s, p) for (key, s), p in zip(keys, fit_all(jobs))]


def memory_score(results, hold, boost):
    """Mean macro-F1, per session, of what the page would show with this exercise memory."""
    return float(np.mean([macro_f1(s["y"], np.asarray(lb.apply_memory(p[a:b], lw.CLASSES, hold, boost)[0]))
                          for _, test, p in results for s, (a, b) in zip(test, bounds(test))]))


def tune_memory(person, live_results, sim_memory):
    """Choose the memory on the participants' study sessions (guesses from models that never saw that person);
    the live sessions (trained with the study sessions) are only scored, to check the choice."""
    study = [r for r in person if r[0] != "live"]
    live = [(key, [s], p) for key, s, p in live_results if key == "live + study"]
    rows = [{"hold_factor": h, "boost": b, "study_people": memory_score(study, h, b), "live_sessions": memory_score(live, h, b)}
            for h in (0, 0.5, 1, 1.5, 2, 3, 4) for b in (0, 0.5, 1, 2, 4)]
    one.write_csv(REPORTS / "memory_tuning.csv", rows)
    best = max(rows, key=lambda r: r["study_people"])
    demo = max(rows, key=lambda r: r["live_sessions"])
    for label, r in [("no memory", rows[0]), ("chosen", best), ("demo", demo),
                     ("simulation's", next(r for r in rows if (r["hold_factor"], r["boost"]) ==
                                           (sim_memory["hold_factor"], sim_memory["boost"])))]:
        log(f"memory {label:13s} hold {r['hold_factor']}, boost {r['boost']}: study people {r['study_people']:.3f}, "
            f"live sessions {r['live_sessions']:.3f}")
    return ({"hold_factor": float(best["hold_factor"]), "boost": float(best["boost"])},
            {"hold_factor": float(demo["hold_factor"]), "boost": float(demo["boost"])})


def report(person, live_results, memory, sim):
    rows = [score_row(g, test, p, memory, sim) for g, test, p in person]
    one.write_csv(REPORTS / "leave_one_person_out.csv", rows)
    show(rows, "Leave one person out (trained on everyone else):")
    live_rows, curve = [], {}
    for key, s, p in live_results:
        if isinstance(key, str):
            live_rows.append({"training": key, **score_row(s["name"], [s], p, memory, sim)})
            if key == "live only":                   # the full live-only fit is the last point of the curve
                curve.setdefault(len({x["name"] for _, x, _ in live_results}) - 1, []).append(live_rows[-1]["real_model"])
                # (the last curve point trains on every other live session, single-exercise ones included)
        else:
            curve.setdefault(key, []).append(macro_f1(s["y"], CLASSES[p.argmax(1)]))
    one.write_csv(REPORTS / "leave_one_live_session_out.csv", live_rows)
    curve_rows = [{"live_training_sessions": k, "mean_macro_f1": float(np.mean(v)), "min": float(np.min(v)),
                   "max": float(np.max(v)), "fits": len(v)} for k, v in sorted(curve.items())]
    one.write_csv(REPORTS / "learning_curve.csv", curve_rows)
    for training in ["live only", "live + study"]:
        show([r for r in live_rows if r["training"] == training], f"Live sessions, one left out, trained on {training}:")
    log("learning curve, live only: " + ", ".join(f"{r['live_training_sessions']} -> {r['mean_macro_f1']:.3f}"
                                                  for r in curve_rows))
    return rows, live_rows


def pieces(y):
    """Piece number of each window: a new piece starts wherever the label changes (an exercise, or a pause)."""
    return np.r_[0, np.cumsum(y[1:] != y[:-1])]


def split_comparison(live, seeds=(0, 1, 2)):
    """Why we split by session: k folds of random activity pieces against leaving one session out (live sessions).
    Same windows, same forest, same number of folds; one macro-F1 over every out-of-fold guess."""
    X, y = np.vstack([s["X"] for s in live]), np.concatenate([s["y"] for s in live])
    session = np.concatenate([np.full(len(s["y"]), i) for i, s in enumerate(live)])
    piece = np.concatenate([pieces(s["y"]) + 10000 * i for i, s in enumerate(live)])
    k = len(live)
    splits = {"by session (leave one out)": [session]}
    first = np.r_[True, piece[1:] != piece[:-1]]          # one row per piece: its id and its label
    for seed in seeds:
        rng = np.random.default_rng(seed)
        plain = dict(zip(piece[first], rng.permutation(first.sum()) % k))   # each piece to a random fold
        balanced = {}                                      # each label's pieces dealt round the folds, random order
        for label in np.unique(y):
            ids, offset = rng.permutation(piece[first][y[first] == label]), rng.integers(k)
            balanced.update({p: (i + offset) % k for i, p in enumerate(ids)})
        splits.setdefault("by activity piece (random)", []).append(np.array([plain[p] for p in piece]))
        splits.setdefault("by activity piece (balanced)", []).append(np.array([balanced[p] for p in piece]))
    jobs = [([{"X": X[fold != f], "y": y[fold != f]}], X[fold == f])
            for folds in splits.values() for fold in folds for f in range(k)]
    probs, rows = iter(fit_all(jobs)), []
    for name, folds in splits.items():
        f1s = []
        for fold in folds:
            pred = np.empty(len(y), dtype=object)
            for f in range(k):
                pred[fold == f] = CLASSES[next(probs).argmax(1)]
            f1s.append(macro_f1(y, pred.astype(str)))
        rows.append({"split": name, "folds": k, "repeats": len(f1s), "macro_f1": float(np.mean(f1s)),
                     "min": float(np.min(f1s)), "max": float(np.max(f1s)), "pieces": len(np.unique(piece))})
        log(f"split {name:28s} macro-F1 {rows[-1]['macro_f1']:.3f}  (repeats {rows[-1]['min']:.3f}-{rows[-1]['max']:.3f})")
    one.write_csv(REPORTS / "split_comparison.csv", rows)


# ----------------------------------------------------------------------------- main

def main():
    data = sessions()
    live = [s for s in data if s["source"] == "live"]
    if "--splits" in sys.argv:
        split_comparison(live)
        return
    for group, name in [(live, "parts_live.png"), ([s for s in data if s["source"] == "study"], "parts_study.png")]:
        check_figure(group, BUILD / name)
    sim = lw.ForestArrays.load(SIM_MODEL)
    person, live_results = leave_one_person_out(data), leave_one_live_session_out(data)
    memory, demo_memory = tune_memory(person, live_results, sim.meta["memory"])
    people, live_rows = report(person, live_results, memory, sim)

    summary = {"live_sessions": len(live), "study_sessions": len(data) - len(live),
               "people": len({s["person"] for s in data}), "window_s": WINDOW_S, "leaf": LEAF, "trees": one.N_TREES,
               "memory": memory, "demo_memory": demo_memory,
               "leave_one_person_out_mean": {k: float(np.mean([r[k] for r in people]))
                                             for k in ["simulation_model", "real_model", "real_model_shown"]},
               "live_sessions_mean": {t: float(np.mean([r["real_model"] for r in live_rows if r["training"] == t]))
                                      for t in ["live only", "live + study"]}}
    (REPORTS / "summary.json").write_text(json.dumps(summary, indent=2))
    log(f"summary: {json.dumps(summary['leave_one_person_out_mean'])}  live: {json.dumps(summary['live_sessions_mean'])}")

    # 6. One model from every session, for the page (copied in by hand if chosen).
    model = one.forest(LEAF, one.N_TREES).fit(np.vstack([s["X"] for s in data]), np.concatenate([s["y"] for s in data]))
    meta = {"window_s": WINDOW_S, "hop_s": HOP_S, "smoothing_frames": 1, "leaf": LEAF, "feature_names": lb.PAIR_NAMES,
            "classes": lw.CLASSES, "knees": 2, "memory": demo_memory, "random_state": one.RANDOM_STATE,
            "trained_on": f"{len(data)} real two-knee brace sessions ({len(live)} live, {len(data) - len(live)} study)"}
    lw.ForestArrays.from_forest(model, meta).save(BUILD / "live_both_model.npz")
    log(f"exported {BUILD / 'live_both_model.npz'} (not installed)")


if __name__ == "__main__":
    main()
