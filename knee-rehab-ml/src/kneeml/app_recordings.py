"""Turn simulated V2.3 sessions into full recordings in the app's upload format (44-column Static4ML CSV).

The simulated cohort stores each repetition as its own short profile (time, simulated knee angle, three textile
resistances). The app instead receives one continuous recording per session and finds the repetitions itself.
To train and test the deployed model on exactly what the app computes, each simulated session is stitched into
one continuous recording per leg:

    rest (calibration, at the session's R0) -> ramp -> rep, hold, rep, hold, ... -> walking-like bout -> ...

What is added between the simulated reps, and is itself simulated (it is not in the V2.3 package):
  - rest:        the opening calibration window at R0, and short holds between reps (small sensor noise);
  - transition:  smooth ramps from the end of one rep to the start of the next (and from R0 to the first rep);
  - walking:     one walking-like bout per leg (about 1 Hz periodic resistance change). This is a simple
                 sinusoid, not a forward-modelled walk; it exists so the model sees periodic non-exercise motion.
Each sample keeps a label (the exercise of the rep it belongs to, or rest / transition / walking) and the
simulated knee angle, so every segment the app finds can be labelled afterwards.

The held-out validation (P07) and test (P08) sessions are regenerated with the package's own generator
(generate_v2.simulate_session, same seeds as evaluation/heldout_synthetic_features.csv), this time keeping the
per-sample profiles. They are evaluation-only and never enter training.
"""
import csv
import sys
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[3] / "DATA" / "Synthetic_Functional_v2_3"
HZ = 100.0
SEVERITIES = ["baseline", "moderate", "severe"]
CHANNELS = ["lateral", "central", "medial"]
# Held-out sessions as built by the package (demo_models.heldout_scenarios): donor, split, session numbers.
HELDOUT = {"validation": ("P07", range(10001, 10011)), "test": ("P08", range(20001, 20011))}

RAW_HEADER = (
    "LEFT", "Left Phone Timestamp", "Left Arduino Timestamp", "Lateral", "Central", "Medial",
    "Quat_W", "Quat_I", "Quat_J", "Quat_K",
    "RIGHT", "Right Phone Timestamp", "Right Arduino Timestamp", "Lateral", "Central", "Medial",
    "Quat_W", "Quat_I", "Quat_J", "Quat_K", "Left Elapsed (s)", "Right Elapsed (s)",
    "LEFT THIGH", "Left Thigh Phone Timestamp", "Left Thigh Arduino Timestamp",
    "Left Thigh Quat_W", "Left Thigh Quat_I", "Left Thigh Quat_J", "Left Thigh Quat_K",
    "Left Thigh Accel_X (m/s2)", "Left Thigh Accel_Y (m/s2)", "Left Thigh Accel_Z (m/s2)",
    "RIGHT THIGH", "Right Thigh Phone Timestamp", "Right Thigh Arduino Timestamp",
    "Right Thigh Quat_W", "Right Thigh Quat_I", "Right Thigh Quat_J", "Right Thigh Quat_K",
    "Right Thigh Accel_X (m/s2)", "Right Thigh Accel_Y (m/s2)", "Right Thigh Accel_Z (m/s2)",
    "Left Thigh Elapsed (s)", "Right Thigh Elapsed (s)",
)
PREAMBLE = ["Device Information", "LEFT Knee Device", "LEFT Device Address", "RIGHT Knee Device", "RIGHT Device Address"]


# ----------------------------------------------------------------------------- loading simulated sessions

def _rows(path):
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _reps_from_profiles(profile_rows, rep_meta):
    """Group profile rows into reps: {(side): [rep dict in recorded order]}."""
    reps = {}
    for row in profile_rows:
        key = (row["side"], row["rep_id"])
        rep = reps.setdefault(key, {"side": row["side"], "rep_id": row["rep_id"], "exercise": row["exercise"],
                                    "movement_label": row["movement_label"], "t": [], "angle": [], "ohms": []})
        rep["t"].append(float(row["t_rep_s"]))
        rep["angle"].append(float(row["simulated_angle_deg"]))
        rep["ohms"].append([float(row[f"{c}_ohms"]) for c in CHANNELS])
    by_side = {"L": [], "R": []}
    for (side, rep_id), rep in sorted(reps.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        meta = rep_meta[(side, rep_id)]
        rep["r0"] = np.array([float(meta[f"{c}_R0"]) for c in CHANNELS])
        for k in ["t", "angle", "ohms"]:
            rep[k] = np.asarray(rep[k], dtype=float)
        by_side[side].append(rep)
    return by_side


def training_sessions(data=DATA):
    """Yield (session_meta, reps_by_side) for the 300 simulated training sessions."""
    meta = {}
    for r in _rows(data / "combined" / "repetitions_all.csv"):
        meta.setdefault(r["session_id"], {})[(r["side"], r["rep_id"])] = r
    for batch in sorted(p for p in data.iterdir() if p.is_dir() and "_batch_" in p.name):
        for path in sorted((batch / "profiles").glob("*.csv")):
            sid = path.stem
            first = next(iter(meta[sid].values()))
            info = {"session_id": sid, "scenario_label": first["scenario_label"], "donor": first["donor_person_id"],
                    "family_id": first["family_id"], "split": "train"}
            yield info, _reps_from_profiles(_rows(path), meta[sid])


def heldout_sessions(split, data=DATA):
    """Regenerate the held-out validation/test sessions with their per-sample profiles (package generator)."""
    if str(data) not in sys.path:
        sys.path.insert(0, str(data))
    import generate_v2 as g                                     # the package's own generator, unchanged
    config = g.read(data / "config.json")
    templates = g.read(data / "prepared" / "templates.json")
    forward = g.read(data / "prepared" / "forward_model.json")
    noise = g.read(data / "prepared" / "noise_calibration.json")
    with np.load(data / "prepared" / "templates.npz", allow_pickle=False) as npz:
        arrays = {k: npz[k] for k in npz.files}
    person, numbers = HELDOUT[split]
    for number in numbers:
        for category in SEVERITIES:
            _, profiles, reps, _ = g.simulate_session(category, number, config, templates["records"], arrays,
                                                      forward, noise, include_profiles=True, donor_override=person)
            sid = reps[0]["session_id"]
            meta = {(r["side"], r["rep_id"]): r for r in reps}
            rows = [{k: str(v) for k, v in p.items()} for p in profiles]
            info = {"session_id": sid, "scenario_label": category, "donor": person,
                    "family_id": reps[0]["family_id"], "split": split}
            yield info, _reps_from_profiles(rows, meta)


# ----------------------------------------------------------------------------- stitching

def _smoothstep(n):
    u = np.linspace(0, 1, n)
    return 3 * u * u - 2 * u * u * u


def _resample(rep):
    """Put one rep on the 100 Hz grid (it starts on a grid point)."""
    n = int(np.floor(rep["t"][-1] * HZ)) + 1
    t = np.arange(n) / HZ
    ohms = np.column_stack([np.interp(t, rep["t"], rep["ohms"][:, j]) for j in range(3)])
    return ohms, np.interp(t, rep["t"], rep["angle"])


def stitch_side(reps, rng, rest_s=1.5, hold_s=(1.0, 2.5), ramp_s=(2.0, 3.0), walk_s=(8.0, 12.0)):
    """One continuous stream for one leg: arrays ohms (n x 3), angle (n), label (n), rep_id (n)."""
    r0 = reps[0]["r0"]
    noise_sd = 0.0015                                            # 0.15% of R0 sensor noise in rest/holds
    parts = []                                                    # (ohms, angle, label, rep_id)

    def add_still(level, angle, seconds, label):
        n = max(1, int(round(seconds * HZ)))
        ohms = level[None, :] * (1 + rng.normal(0, noise_sd, (n, 3)))
        parts.append((ohms, np.full(n, angle), [label] * n, [""] * n))

    def add_ramp(a_level, b_level, a_angle, b_angle, seconds):
        n = max(2, int(round(seconds * HZ)))
        w = _smoothstep(n)[:, None]
        ohms = (a_level + (b_level - a_level) * w) * (1 + rng.normal(0, noise_sd, (n, 3)))
        parts.append((ohms, a_angle + (b_angle - a_angle) * w[:, 0], ["transition"] * n, [""] * n))

    def add_walk(level, angle, seconds):
        n = int(round(seconds * HZ))
        t = np.arange(n) / HZ
        freq = rng.uniform(0.85, 1.15)                           # about one stride per second
        amp = rng.uniform(0.10, 0.25, 3)                          # 10-25% resistance swing per channel
        phase = rng.uniform(0, 2 * np.pi, 3)
        wave = np.sin(2 * np.pi * freq * t[:, None] + phase) * amp
        ohms = level[None, :] * (1 + wave) * (1 + rng.normal(0, noise_sd, (n, 3)))
        knee = angle + 30 * (1 - np.cos(2 * np.pi * freq * t)) / 2
        parts.append((ohms, knee, ["walking"] * n, [""] * n))

    first_ohms, first_angle = _resample(reps[0])
    add_still(r0, first_angle[0], rest_s, "rest")                 # calibration window at R0
    add_ramp(r0, first_ohms[0], first_angle[0], first_angle[0], rng.uniform(*ramp_s))
    walk_after = len(reps) // 3 - 1                               # after the first exercise block
    last_level, last_angle = None, None
    for i, rep in enumerate(reps):
        ohms, angle = _resample(rep)
        if last_level is not None:
            add_still(last_level, last_angle, rng.uniform(*hold_s) / 2, "rest")
            add_ramp(last_level, ohms[0], last_angle, angle[0], rng.uniform(*ramp_s))
            add_still(ohms[0], angle[0], rng.uniform(*hold_s) / 2, "rest")
        parts.append((ohms, angle, [rep["exercise"]] * len(angle), [rep["rep_id"]] * len(angle)))
        last_level, last_angle = ohms[-1], angle[-1]
        if i == walk_after:
            add_still(last_level, last_angle, 1.0, "rest")
            add_walk(last_level, last_angle, rng.uniform(*walk_s))
            add_still(last_level, last_angle, 1.0, "rest")
    add_still(last_level, last_angle, rest_s, "rest")
    ohms = np.vstack([p[0] for p in parts])
    return {"ohms": np.round(ohms, 4), "angle": np.concatenate([p[1] for p in parts]),
            "label": sum((p[2] for p in parts), []), "rep_id": sum((p[3] for p in parts), []), "r0": r0}


def stitch_session(reps_by_side, seed):
    rng = np.random.default_rng(seed)
    streams = {side: stitch_side(reps_by_side[side], rng) for side in ["L", "R"]}
    n = max(len(s["angle"]) for s in streams.values())
    for s in streams.values():                                   # pad the shorter leg with rest
        extra = n - len(s["angle"])
        if extra:
            level = s["ohms"][-1]
            s["ohms"] = np.vstack([s["ohms"], np.round(level * (1 + rng.normal(0, 0.0015, (extra, 3))), 4)])
            s["angle"] = np.concatenate([s["angle"], np.full(extra, s["angle"][-1])])
            s["label"] += ["rest"] * extra
            s["rep_id"] += [""] * extra
        s["time"] = np.arange(n) / HZ
    return streams


ONE_LEG = ("heel_slide", "seated_knee_extension")   # one knee moves, the other rests; sit-to-stand uses both


def stitch_together(reps_by_side, seed, rest_s=1.5, hold_s=(1.0, 2.5), ramp_s=(2.0, 3.0), walk_s=(8.0, 12.0)):
    """Both knees on ONE timeline, as a person does the protocol (for the live two-knee model).

    stitch_session above puts each leg on its own random timeline, so the two simulated knees do not move in step.
    Here, exercise blocks follow the session's order:
      - heel slide, seated knee extension: all left-knee reps, then all right-knee reps; the other knee rests but
        moves a little with the exercising one (follow(): 0-40% of its change, as on the real brace);
      - sit-to-stand: left rep k and right rep k together (the shorter one holds at its end until both finish);
      - one walking bout after the first block, both knees, half a stride apart.
    One label per sample for the person: the exercise while any knee is in a rep, else rest/transition/walking.
    Returns {"L": {"ohms", "angle"}, "R": {...}, "label", "rep_id", "time"}.
    """
    rng = np.random.default_rng(seed)
    noise_sd = 0.0015
    knees = {side: {"level": reps_by_side[side][0]["r0"], "angle": _resample(reps_by_side[side][0])[1][0],
                    "ohms": [], "angles": []} for side in "LR"}
    labels, rep_ids = [], []

    def still(side, n):
        k = knees[side]
        k["ohms"].append(k["level"][None, :] * (1 + rng.normal(0, noise_sd, (n, 3))))
        k["angles"].append(np.full(n, k["angle"]))

    def ramp(side, level, angle, n):
        k, w = knees[side], _smoothstep(n)[:, None]
        k["ohms"].append((k["level"] + (level - k["level"]) * w) * (1 + rng.normal(0, noise_sd, (n, 3))))
        k["angles"].append(k["angle"] + (angle - k["angle"]) * w[:, 0])
        k["level"], k["angle"] = level, angle

    def move(side, ohms, angle, n):
        """Play a rep, then hold its last value until n samples."""
        k = knees[side]
        k["ohms"].append(np.vstack([ohms, ohms[-1] * (1 + rng.normal(0, noise_sd, (n - len(ohms), 3)))]))
        k["angles"].append(np.concatenate([angle, np.full(n - len(angle), angle[-1])]))
        k["level"], k["angle"] = ohms[-1], angle[-1]

    def follow(side, mover_ohms, n):
        """The resting knee is not dead still on a real brace (body sway, weight shift, the brace itself): it moves
        with the exercising knee by a random 0-40% of that knee's relative change, with its own channel mix.
        Measured on the real brace: the resting knee moved about 19% as much as the exercising one."""
        k = knees[side]
        rel = (mover_ohms / mover_ohms[0] - 1).mean(axis=1)
        rel = np.concatenate([rel, np.full(n - len(rel), rel[-1])])
        mix = rng.uniform(0.3, 1.0, 3) * rng.choice([-1.0, 1.0], 3) * rng.uniform(0.0, 0.4)
        k["ohms"].append(k["level"][None, :] * (1 + rel[:, None] * mix) * (1 + rng.normal(0, noise_sd, (n, 3))))
        k["angles"].append(np.full(n, k["angle"]))

    def both_still(seconds, label="rest"):
        n = max(1, int(round(seconds * HZ)))
        still("L", n), still("R", n)
        labels.extend([label] * n), rep_ids.extend([""] * n)

    def rep_block(movers):
        """movers: {side: rep}. Ramp to the start, short hold, the rep(s) together; resting knees stay still."""
        played = {side: _resample(rep) for side, rep in movers.items()}
        n = max(2, int(round(rng.uniform(*ramp_s) * HZ)))
        for side in "LR":
            ramp(side, played[side][0][0], played[side][1][0], n) if side in movers else still(side, n)
        labels.extend(["transition"] * n), rep_ids.extend([""] * n)
        both_still(rng.uniform(*hold_s) / 2)
        n = max(len(angle) for _, angle in played.values())
        for side in "LR":
            if side in movers:
                move(side, *played[side], n)
            elif movers:                                          # the resting knee of a one-leg exercise
                follow(side, played[next(iter(movers))][0], n)
            else:
                still(side, n)
        rep = next(iter(movers.values()))
        labels.extend([rep["exercise"]] * n)
        rep_ids.extend(["+".join(f"{side}:{r['rep_id']}" for side, r in movers.items())] * n)
        both_still(rng.uniform(*hold_s) / 2)

    def walk(seconds):
        n = int(round(seconds * HZ))
        t, freq = np.arange(n) / HZ, rng.uniform(0.85, 1.15)
        for side, shift in [("L", 0.0), ("R", np.pi)]:             # the knees alternate: half a stride apart
            k = knees[side]
            wave = np.sin(2 * np.pi * freq * t[:, None] + shift + rng.uniform(-0.3, 0.3, 3)) * rng.uniform(0.10, 0.25, 3)
            k["ohms"].append(k["level"][None, :] * (1 + wave) * (1 + rng.normal(0, noise_sd, (n, 3))))
            k["angles"].append(k["angle"] + 30 * (1 - np.cos(2 * np.pi * freq * t + shift)) / 2)
        labels.extend(["walking"] * n), rep_ids.extend([""] * n)

    both_still(rest_s)                                            # calibration second: both knees still
    order = list(dict.fromkeys(r["exercise"] for r in reps_by_side["L"] + reps_by_side["R"]))
    for b, exercise in enumerate(order):
        block = {side: [r for r in reps_by_side[side] if r["exercise"] == exercise] for side in "LR"}
        if exercise in ONE_LEG:
            for side in "LR":
                for rep in block[side]:
                    rep_block({side: rep})
        else:                                                     # sit-to-stand: both knees together
            for k in range(max(len(block["L"]), len(block["R"]))):
                rep_block({side: block[side][k] for side in "LR" if k < len(block[side])})
        if b == 0:
            both_still(1.0)
            walk(rng.uniform(*walk_s))
            both_still(1.0)
    both_still(rest_s)
    out = {side: {"ohms": np.round(np.vstack(knees[side]["ohms"]), 4), "angle": np.concatenate(knees[side]["angles"])}
           for side in "LR"}
    out.update(label=labels, rep_id=rep_ids, time=np.arange(len(labels)) / HZ)
    assert all(len(out[side]["ohms"]) == len(labels) for side in "LR")
    return out


def write_static4ml(path, streams, start_ms=(1000, 2000)):
    """Write the two knee streams in the app's 44-column upload format (thigh blocks left empty)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(streams["L"]["time"])
    with open(path, "w", encoding="utf-8", newline="") as handle:
        w = csv.writer(handle, lineterminator="\n")
        for name in PREAMBLE:
            w.writerow([name, "simulated (V2.3 synthetic cohort)"])
        w.writerow([])
        w.writerow(RAW_HEADER)
        for i in range(n):
            row = [""] * 44
            for side, start, elapsed, offset in [("L", 0, 20, start_ms[0]), ("R", 10, 21, start_ms[1])]:
                s = streams[side]
                row[start] = "LEFT" if side == "L" else "RIGHT"
                row[start + 2] = f"{offset + s['time'][i] * 1000:.0f}"
                row[start + 3:start + 6] = [f"{v:.4f}" for v in s["ohms"][i]]
                row[elapsed] = f"{s['time'][i]:.2f}"
            w.writerow(row)
    return path


def label_segments(items, streams, min_share=0.6):
    """Label each app segment from the stitched sample labels.

    An app segment gets an exercise when at least `min_share` of its samples belong to reps of that exercise,
    `none_detected` when at least `min_share` are rest / transition / walking, and None (ambiguous, left out of
    training and counted separately in evaluation) otherwise. The regression targets are the simulated knee
    angle's minimum and range inside the segment.
    """
    out = []
    for item in items:
        s = streams[item["side"]]
        i0 = int(round(item["start_s"] * HZ))
        i1 = int(round(item["end_s"] * HZ)) + 1
        labels = s["label"][i0:i1]
        counts = {}
        for lab in labels:
            key = "none_detected" if lab in ("rest", "transition", "walking") else lab
            counts[key] = counts.get(key, 0) + 1
        best = max(counts, key=counts.get)
        share = counts[best] / len(labels)
        angle = s["angle"][i0:i1]
        negative = {lab: labels.count(lab) for lab in ("rest", "transition", "walking")}
        out.append({"label": best if share >= min_share else None, "share": share,
                    "negative_kind": max(negative, key=negative.get) if best == "none_detected" else "",
                    "rep_ids": sorted(set(r for r in s["rep_id"][i0:i1] if r)),
                    "min_angle": float(angle.min()), "rom": float(np.ptp(angle))})
    return out
