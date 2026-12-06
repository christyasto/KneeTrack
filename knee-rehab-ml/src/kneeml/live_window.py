"""Live exercise guess from the last few seconds of the textile signal (sliding-window classifier).

The deployed model labels a whole repetition once it has ended (about 2 s after the rep, see docs/APP_MODEL.md).
This module gives a running guess instead, the way live computer-vision demos do: every 0.1 s it looks at the
last W seconds of one knee's three textile channels and says what is happening now:

    heel_slide | seated_knee_extension | sit_to_stand | none_detected (rest, transition, walking)

Everything here is causal (a window never uses samples after its last one), so the same code runs on a stored
recording and on a live Bluetooth stream. It needs NumPy only, so the web server can copy this one file.

Pipeline, per leg:
    ohms (n x 3) --calibrate--> z = % change from R0 (R0 = median of the first 1 s, as in the app)
                 --smooth-----> trailing 0.25 s moving average (the app's 25 samples, made causal)
                 --windows----> 27 features over the last W seconds (FEATURE_NAMES)
                 --forest-----> class probabilities, averaged over the last few guesses (smoothing)
"""
import numpy as np

HZ = 100.0
CLASSES = ["heel_slide", "seated_knee_extension", "sit_to_stand", "none_detected"]
NEGATIVE = ("rest", "transition", "walking")
CHANNELS = ["lateral", "central", "medial"]
CALIBRATION_S = 1.0            # the app's calibration_window_s
CALIBRATION_MAX_CV = 0.1       # the app's calibration_max_cv
SMOOTHING_SAMPLES = 25         # the app's smoothing_samples (0.25 s), here as a trailing average
ACTIVITY_THRESHOLD = 15.0      # % of R0 per second, summed over channels: the app's rep-finder threshold
STILL_S = 0.3                  # stillness this long ends a movement (for seconds_moving)
MOVING_CAP_S = 10.0            # seconds_moving is capped here (the app's longest rep)
VELOCITY_S = 0.2               # "velocity now" is the change over the last 0.2 s

PER_CHANNEL = ["level", "now", "std", "range", "change", "mean_abs_velocity", "velocity_now"]
LEVEL_FEATURES = {"level", "now"}   # absolute position relative to R0: informative but sensitive to drift
FEATURE_NAMES = [f"{c}_{s}" for c in CHANNELS for s in PER_CHANNEL]
FEATURE_NAMES += ["corr_lateral_central", "corr_lateral_medial", "corr_central_medial",
                  "activity_now", "active_fraction", "seconds_moving"]
FEATURE_SETS = {
    "all": list(range(len(FEATURE_NAMES))),
    "shape_only": [i for i, n in enumerate(FEATURE_NAMES) if n.split("_", 1)[1] not in LEVEL_FEATURES],
}


# ----------------------------------------------------------------------------- signal preparation

def calibrate(ohms, time):
    """% change from R0, with R0 the median of the first CALIBRATION_S seconds (the app's prepare_stream)."""
    ohms = np.asarray(ohms, float)
    first = ohms[np.asarray(time) <= time[0] + CALIBRATION_S]
    if len(first) < 20:
        raise ValueError("Need at least 1 s of still signal to calibrate")
    cv = first.std(axis=0) / first.mean(axis=0)
    if np.any(cv > CALIBRATION_MAX_CV):
        raise ValueError("The calibration second is not still (CV > 0.1); hold the leg still and restart")
    r0 = np.median(first, axis=0)
    return 100.0 * (ohms / r0 - 1.0), r0


def trailing_mean(z, width=SMOOTHING_SAMPLES):
    """Causal moving average: each sample is the mean of itself and the width-1 before it (fewer at the start)."""
    c = np.cumsum(np.vstack([np.zeros((1, z.shape[1])), z]), axis=0)
    idx = np.arange(1, len(z) + 1)
    lo = np.maximum(0, idx - width)
    return (c[idx] - c[lo]) / (idx - lo)[:, None]


def activity(smooth, hz=HZ):
    """Summed |d smooth / dt| over the channels, % of R0 per second (as the app's rep finder)."""
    rate = np.abs(np.diff(smooth, axis=0)).sum(axis=1) * hz
    return np.concatenate([[0.0], rate])


def seconds_moving(rate, hz=HZ):
    """Seconds since the leg was last still for STILL_S (a causal stand-in for a rep's duration so far)."""
    m = int(round(STILL_S * hz))
    below = np.concatenate([[0], np.cumsum(rate < ACTIVITY_THRESHOLD)])
    idx = np.arange(len(rate))
    still = (idx >= m - 1) & (below[idx + 1] - below[np.maximum(idx + 1 - m, 0)] == m)   # last m samples all still
    last = np.maximum.accumulate(np.where(still, np.arange(len(rate)), -1))
    since = np.where(last >= 0, np.arange(len(rate)) - last, np.arange(len(rate)) + 1) / hz
    return np.minimum(since, MOVING_CAP_S)


def prepare(ohms, time):
    """Everything window_features needs for one leg, computed once for the whole stream."""
    z, r0 = calibrate(ohms, time)
    smooth = trailing_mean(z)
    rate = activity(smooth)
    return {"z": z, "smooth": smooth, "rate": rate, "moving": seconds_moving(rate), "r0": r0}


# ----------------------------------------------------------------------------- window features

def _corr(a, b):
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    den = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
    return np.divide((a * b).sum(axis=1), den, out=np.zeros(len(a)), where=den > 1e-9)


def window_features(prep, ends, window_s, hz=HZ):
    """FEATURE_NAMES for windows ending at sample indices `ends` (inclusive), each window_s long.

    Ends earlier than one full window (or inside the calibration second) are not allowed."""
    n = int(round(window_s * hz))
    ends = np.asarray(ends, dtype=int)
    if len(ends) == 0:
        return np.empty((0, len(FEATURE_NAMES)))
    if ends.min() < max(n - 1, int(CALIBRATION_S * hz)):
        raise ValueError("A window starts before the stream does")
    k = int(round(VELOCITY_S * hz))
    starts = ends - n + 1
    view_z = np.lib.stride_tricks.sliding_window_view(prep["z"], n, axis=0)        # (N-n+1, 3, n)
    view_s = np.lib.stride_tricks.sliding_window_view(prep["smooth"], n, axis=0)
    wz, ws = view_z[starts], view_s[starts]                                        # (m, 3, n)
    vel = np.abs(np.diff(ws, axis=2)) * hz
    cols = []
    for c in range(3):
        z, s = wz[:, c, :], ws[:, c, :]
        cols += [z.mean(axis=1), s[:, -1], z.std(axis=1), z.max(axis=1) - z.min(axis=1),
                 s[:, -1] - s[:, 0], vel[:, c, :].mean(axis=1), (s[:, -1] - s[:, -1 - k]) / VELOCITY_S]
    cols += [_corr(ws[:, 0], ws[:, 1]), _corr(ws[:, 0], ws[:, 2]), _corr(ws[:, 1], ws[:, 2])]
    rate = np.lib.stride_tricks.sliding_window_view(prep["rate"], n)[starts]
    cols += [prep["rate"][ends], (rate > ACTIVITY_THRESHOLD).mean(axis=1), prep["moving"][ends]]
    return np.column_stack(cols)


def window_labels(sample_labels, ends):
    """The class of each window's last sample: what is happening 'now' (rest/transition/walking -> none)."""
    lab = np.asarray(sample_labels, dtype=object)[np.asarray(ends, dtype=int)]
    return np.array(["none_detected" if x in NEGATIVE else x for x in lab])


def smooth_probabilities(p, frames):
    """Average each guess with the frames-1 guesses before it (causal; fewer at the start)."""
    if frames <= 1:
        return p
    c = np.cumsum(np.vstack([np.zeros((1, p.shape[1])), p]), axis=0)
    idx = np.arange(1, len(p) + 1)
    lo = np.maximum(0, idx - frames)
    return (c[idx] - c[lo]) / (idx - lo)[:, None]


# ----------------------------------------------------------------------------- exported model

class ForestArrays:
    """A trained random forest as flat arrays: predicts with NumPy alone (no training code needed).

    Built from our scratch.RandomForest by from_forest(); saved and loaded as one .npz file."""

    def __init__(self, left, right, feature, threshold, value, roots, classes, meta):
        self.left, self.right, self.feature, self.threshold = left, right, feature, threshold
        self.value, self.roots, self.classes, self.meta = value, roots, list(classes), dict(meta)

    @classmethod
    def from_forest(cls, forest, meta):
        parts = {k: [] for k in ["left", "right", "feature", "threshold", "value"]}
        roots, offset = [], 0
        for tree in forest.trees_:
            shift = lambda a: np.where(a >= 0, a + offset, -1)  # noqa: E731
            parts["left"].append(shift(tree.left_))
            parts["right"].append(shift(tree.right_))
            parts["feature"].append(tree.feature_)
            parts["threshold"].append(tree.threshold_)
            parts["value"].append(tree.value_)
            roots.append(offset)
            offset += len(tree.left_)
        cat = {k: np.concatenate(v) for k, v in parts.items()}
        return cls(cat["left"].astype(np.int32), cat["right"].astype(np.int32), cat["feature"].astype(np.int16),
                   cat["threshold"].astype(np.float64), cat["value"].astype(np.float32),
                   np.array(roots, dtype=np.int32), [str(c) for c in forest.classes_], meta)

    def predict_proba(self, X):
        X = np.asarray(X, float)
        total = np.zeros((len(X), len(self.classes)))
        for root in self.roots:
            node = np.full(len(X), root)
            active = self.left[node] >= 0
            while active.any():
                idx = np.flatnonzero(active)
                go_left = X[idx, self.feature[node[idx]]] <= self.threshold[node[idx]]
                node[idx] = np.where(go_left, self.left[node[idx]], self.right[node[idx]])
                active = self.left[node] >= 0
            total += self.value[node]
        return total / len(self.roots)

    def save(self, path):
        import json
        np.savez_compressed(path, left=self.left, right=self.right, feature=self.feature, threshold=self.threshold,
                            value=self.value, roots=self.roots, classes=np.array(self.classes),
                            meta=np.array(json.dumps(self.meta, sort_keys=True)))

    @classmethod
    def load(cls, path):
        import json
        with np.load(path, allow_pickle=False) as z:
            return cls(z["left"], z["right"], z["feature"], z["threshold"], z["value"], z["roots"],
                       z["classes"].tolist(), json.loads(str(z["meta"])))


# ----------------------------------------------------------------------------- live use

class LegStream:
    """One knee's live samples -> all FEATURE_NAMES for each new window end (every hop_s seconds).

    It keeps only the last few seconds, and gives the same numbers as window_features on the whole recording.
    The first second must be still (it sets R0); push raises ValueError if it is not."""

    def __init__(self, window_s, hop_s, hz=HZ):
        self.window_s, self.hop_s, self.hz = window_s, hop_s, hz
        # Keep enough history that seconds_moving (capped at 10 s) and the window see what the full stream would.
        self.keep = int(round((MOVING_CAP_S + STILL_S + window_s) * hz)) + SMOOTHING_SAMPLES + 2
        self.time, self.ohms, self.r0 = [], [], None
        self.offset = 0                       # absolute sample index of buffer row 0
        self.next_end = None                  # absolute sample index of the next window end

    def push(self, time, ohms):
        """Add samples; return (features of the new windows (m x 27), the time of each window's last sample)."""
        self.time.extend(np.atleast_1d(time).tolist())
        self.ohms.extend(np.atleast_2d(ohms).tolist())
        if self.r0 is None:
            t = np.array(self.time)
            if t[-1] - t[0] < CALIBRATION_S:
                return np.empty((0, len(FEATURE_NAMES))), []
            calib = np.array(self.ohms)[t <= t[0] + CALIBRATION_S + 1e-9]
            cv = calib.std(axis=0) / calib.mean(axis=0)
            if np.any(cv > CALIBRATION_MAX_CV):
                raise ValueError("The calibration second is not still (CV > 0.1); hold the leg still and restart")
            self.r0 = np.median(calib, axis=0)
        # Recompute the causal signals on the kept buffer (a few thousand samples: well under a millisecond).
        # Its first rows differ slightly from the full stream (shorter moving average), but windows only use
        # the buffer's last seconds and seconds_moving is capped, so every feature comes out the same.
        drop = max(0, len(self.ohms) - self.keep)
        if drop:
            del self.ohms[:drop], self.time[:drop]
            self.offset += drop
        z = 100.0 * (np.array(self.ohms) / self.r0 - 1.0)
        smooth = trailing_mean(z)
        rate = activity(smooth, self.hz)
        prep = {"z": z, "smooth": smooth, "rate": rate, "moving": seconds_moving(rate, self.hz)}
        n = int(round(self.window_s * self.hz))
        hop = int(round(self.hop_s * self.hz))
        if self.next_end is None:   # first full window after calibration, on the grid n-1, n-1+hop, ...
            first = max(n - 1, int(CALIBRATION_S * self.hz))
            self.next_end = first + (-(first - (n - 1))) % hop
        ends = []
        while self.next_end <= self.offset + len(z) - 1:
            ends.append(self.next_end - self.offset)
            self.next_end += hop
        if not ends:
            return np.empty((0, len(FEATURE_NAMES))), []
        return window_features(prep, ends, self.window_s, self.hz), [float(self.time[e]) for e in ends]


class LiveClassifier:
    """Feed it samples as they arrive from one knee board; it returns a guess every `hop_s` seconds.

        live = LiveClassifier(ForestArrays.load("live_window_model.npz"))
        for packet in stream:                       # time in s (board clock), ohms (k x 3: lateral, central, medial)
            for guess in live.push(time, ohms):     # [] until 1 s of calibration and one full window
                show(guess["label"], guess["probabilities"])

    Same numbers as the batch evaluation (LegStream does the buffering). The first second must be still."""

    def __init__(self, model, hz=HZ):
        meta = model.meta
        self.model, self.frames, self.recent = model, meta["smoothing_frames"], []
        self.columns = FEATURE_SETS[meta["feature_set"]]
        self.stream = LegStream(meta["window_s"], meta["hop_s"], hz)

    def push(self, time, ohms):
        X, times = self.stream.push(time, ohms)
        if not len(X):
            return []
        out = []
        for row, t in zip(self.model.predict_proba(X[:, self.columns]), times):
            self.recent = (self.recent + [row])[-self.frames:]
            avg = np.mean(self.recent, axis=0)
            out.append({"time": t, "label": self.model.classes[int(avg.argmax())],
                        "probabilities": dict(zip(self.model.classes, map(float, avg)))})
        return out
