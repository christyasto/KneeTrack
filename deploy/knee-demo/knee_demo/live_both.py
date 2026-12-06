"""Live exercise guess from BOTH knees (6 sensors): one answer for the person, every 0.1 s.

The per-knee live model (live_window.py) guesses each knee on its own, so the two knees can disagree, and it never
sees that sit-to-stand bends both knees together. This model looks at both knees at once:

    left knee  (3 sensors) --LegStream--> 27 window features --+
                                                                +--> pair_features (55) --> forest --> one label
    right knee (3 sensors) --LegStream--> 27 window features --+

pair_features orders the two knees by how much they move in the window ("active" knee first, "other" knee second),
so the model does not care which leg is which: a left heel slide and a right heel slide look the same to it.
Like live_window.py it needs NumPy only, so the web server can copy this file next to live_window.py.
"""
import numpy as np

from . import live_window as lw

LEGS = ("left", "right")
_VELOCITY = [lw.FEATURE_NAMES.index(f"{c}_mean_abs_velocity") for c in lw.CHANNELS]
PAIR_NAMES = ([f"active_{n}" for n in lw.FEATURE_NAMES] + [f"other_{n}" for n in lw.FEATURE_NAMES]
              + ["knees_movement_ratio"])
MAX_WAITING = 50          # guesses one knee may run ahead of the other (5 s) before old ones are dropped


def knee_movement(F):
    """How much a knee moves in each window: summed mean |velocity| of its three sensors (% of R0 per s)."""
    return F[:, _VELOCITY].sum(axis=1)


def pair_features(F_left, F_right):
    """Two knees' window features (m x 27 each) -> m x 55: active knee, other knee, movement ratio (0 to 1).

    The ratio is near 0 when one knee moves alone (heel slide, knee extension) and near 1 when both move
    (sit-to-stand, walking)."""
    a_left, a_right = knee_movement(F_left), knee_movement(F_right)
    left_first = (a_left >= a_right)[:, None]
    active = np.where(left_first, F_left, F_right)
    other = np.where(left_first, F_right, F_left)
    ratio = np.minimum(a_left, a_right) / np.maximum(np.maximum(a_left, a_right), 1e-9)
    return np.column_stack([active, other, ratio])


class ExerciseMemory:
    """Remembers the last exercise, so a pause between reps does not read as "no exercise".

    Per guess (every hop_s):
      - lean: while an exercise is remembered, its probability is multiplied by (1 + boost) before choosing;
      - hold: when the guess turns to none_detected, the remembered exercise stays on for up to
        hold_factor x (duration of the last rep), at least 1 s and at most 8 s; after that it is forgotten;
      - a different exercise that still wins after the lean replaces the remembered one at once.
    hold_factor = boost = 0 gives the model's own guesses unchanged. Causal: the same code runs live and offline."""

    def __init__(self, classes, hold_factor=0.0, boost=0.0, hop_s=0.1, min_hold_s=1.0, max_hold_s=8.0):
        self.classes, self.none = list(classes), list(classes).index("none_detected")
        self.hold_factor, self.boost, self.hop_s = hold_factor, boost, hop_s
        self.min_hold_s, self.max_hold_s = min_hold_s, max_hold_s
        self.current, self.run, self.last_rep, self.quiet = None, 0.0, 0.0, 0.0

    def step(self, p):
        """Probabilities of one guess -> (index of the label to show, True if it is held through a pause)."""
        p = np.asarray(p, float).copy()
        if self.current is not None and self.boost:
            p[self.current] *= 1 + self.boost
        guess = int(p.argmax())
        if guess != self.none:
            if guess != self.current:                    # a new exercise starts
                self.current, self.run, self.last_rep = guess, 0.0, 0.0
            self.run += self.hop_s
            self.quiet = 0.0
            return guess, False
        if self.run:                                     # a rep (or the moving part of one) just ended
            self.last_rep, self.run = self.run, 0.0
        if self.current is not None and self.hold_factor:
            hold = min(max(self.hold_factor * self.last_rep, self.min_hold_s), self.max_hold_s)
            self.quiet += self.hop_s
            if self.quiet <= hold + 1e-9:
                return self.current, True
        self.current = None
        return guess, False


def apply_memory(P, classes, hold_factor, boost, hop_s=0.1):
    """ExerciseMemory over one recording's guesses (rows of P, in time order) -> labels shown, held flags."""
    memory = ExerciseMemory(classes, hold_factor, boost, hop_s)
    steps = [memory.step(p) for p in P]
    return np.array(classes)[[i for i, _ in steps]], np.array([held for _, held in steps])


class LiveBoth:
    """Feed it packets from both knee boards; it returns one guess for the person every hop_s seconds.

        live = LiveBoth(ForestArrays.load("live_both_model.npz"))
        for leg, time, ohms in packets:             # leg "left"/"right"; ohms k x 3 (lateral, central, medial)
            for guess in live.push(leg, time, ohms):
                show(guess["label"], guess["probabilities"])   # label after ExerciseMemory; model_label before

    Both boards must start together (the first second of each sets its R0; push raises ValueError if a knee moved).
    The k-th window of the left knee is paired with the k-th window of the right knee: both run at 100 Hz from
    the same Start, so these cover the same 2 s. Guesses wait until both knees have reached that window."""

    def __init__(self, model, hz=lw.HZ):
        meta = model.meta
        self.model, self.frames, self.recent = model, meta["smoothing_frames"], []
        self.streams = {leg: lw.LegStream(meta["window_s"], meta["hop_s"], hz) for leg in LEGS}
        settings = meta.get("memory", {"hold_factor": 0.0, "boost": 0.0})   # tuned by scripts/run_live_memory.py
        self.memory = ExerciseMemory(model.classes, settings["hold_factor"], settings["boost"], meta["hop_s"])
        self.waiting = {leg: [] for leg in LEGS}       # (features, time) not yet paired with the other knee

    def push(self, leg, time, ohms):
        X, times = self.streams[leg].push(time, ohms)
        self.waiting[leg] += list(zip(X, times))
        if len(self.waiting[leg]) > MAX_WAITING:        # the other board has stopped sending
            del self.waiting[leg][:-MAX_WAITING]
        n = min(len(w) for w in self.waiting.values())
        if not n:
            return []
        left, right = ([row for row, _ in self.waiting[side][:n]] for side in LEGS)
        times = [t for _, t in self.waiting["left"][:n]]   # the two boards have separate clocks: report the left one
        for side in LEGS:
            del self.waiting[side][:n]
        out = []
        for row, t in zip(self.model.predict_proba(pair_features(np.array(left), np.array(right))), times):
            self.recent = (self.recent + [row])[-self.frames:]
            avg = np.mean(self.recent, axis=0)
            shown, held = self.memory.step(avg)
            out.append({"time": t, "label": self.model.classes[shown], "held": held,
                        "model_label": self.model.classes[int(avg.argmax())],
                        "probabilities": dict(zip(self.model.classes, map(float, avg)))})
        return out
