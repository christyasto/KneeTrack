"""Offline data-drift check for the knee-brace model (NumPy only).

Compares a REFERENCE set of raw brace recordings (data the model did not train on, e.g. held-out
recordings) with a CURRENT set (e.g. recent uploads in the app's data/sources folder, or simulated
drift files from ops/make_drift_csv.py). Both sets go through the app's own code, so the numbers
match what the deployed model sees:

    raw CSV -> knee_demo.raw.validate_and_segment -> extract_features (22 features)
            -> knee_demo.forest.predict_batch (approved model release)

The result is one verdict, Stable / Changing / Drift Detected, built from six checks:

1. Features, one at a time: KS distance D, PSI (population stability index) and a significance test.
2. Features, all together: can a logistic regression (our own NumPy code) tell old from new
   recordings? Scored by AUC on recordings it did not train on (0.5 = cannot tell them apart).
3. Predicted exercise mix: chi-square statistic.
4. "Uncertain" rate: share of segments where the model declined to answer.
5. Sensor health: resistance creep during a recording (%/min), rest noise and rest level.
6. Rejected uploads: share of files the app refused, by reason.

Significance, for checks 1, 3, 4 and 5, always comes from the same idea: shuffle WHOLE recordings
between "reference" and "current" many times and count how often chance alone gives a gap as big as
the one observed. Shuffling recordings (not segments) matters: segments cut from one recording share
its rest offset, so they are not independent, and segment-level tests raise false alarms. For the 22
features the shuffle uses the largest D over all features in each shuffle (Westfall-Young), so the
22 tests together keep a 5% false-alarm rate.

Usage (from deploy/knee-demo):
    python ops/drift_check.py --release release --reference REF_DIR --current CUR_DIR \
        --html drift-report.html --json drift-report.json

Exit code: 0 = Stable or Changing, 1 = Drift Detected, 2 = could not run.
Needs only the app's own requirements (NumPy, pydantic). No SciPy, no Evidently.
"""
import argparse
import dataclasses
import hashlib
import html
import itertools
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from knee_demo.bundle import admit_release  # noqa: E402
from knee_demo.common import AppError  # noqa: E402
from knee_demo.forest import predict_batch  # noqa: E402
from knee_demo.raw import extract_features, validate_and_segment  # noqa: E402
from knee_demo.schemas import CLASSES, FEATURES  # noqa: E402
from knee_demo.settings import Settings  # noqa: E402

ALPHA = 0.05
MIN_SEGMENTS = 20       # each set needs at least this many segments to judge drift
MIN_RECORDINGS = 5      # ... and this many recordings (the shuffle test works on recordings)
PERMUTATIONS = 1999     # random shuffles when exact enumeration is too large
EXACT_LIMIT = 5000      # enumerate every split when there are at most this many
SEED = 20261201

# Alert rules. They are fixed in advance, not tuned to the demo scenarios.
PSI_CHANGING, PSI_DRIFT = 0.10, 0.25          # industry convention for PSI
AUC_CHANGING, AUC_DRIFT = 0.60, 0.75          # 0.5 = old and new cannot be told apart
CREEP_CHANGING, CREEP_DRIFT = 0.5, 2.0        # change in median creep, % of rest level per minute
UNCERTAIN_DRIFT_RISE = 0.05                # absolute rise in the "uncertain" share
REJECT_CHANGING, REJECT_DRIFT = 0.10, 0.25    # absolute rise in the share of rejected files
CREEP_BLOCK_S = 10.0                     # creep follows the resting baseline in 10 s blocks
CREEP_SMOOTH_S = 0.5                     # ... after a 0.5 s moving average (removes sensor noise)
LEVELS = ["Stable", "Changing", "Drift Detected"]
CHANNELS = ["lateral", "central", "medial"]

ACTIONS = {
    "features": {
        "Changing": "Note which features moved; compare again with next week's uploads.",
        "Drift Detected": "Find the cause (brace fit, new brace batch, new kind of patient). If it persists, collect "
               "labelled recordings from the new data, retrain, and re-approve through the release gate."},
    "domain": {
        "Changing": "New recordings are starting to look different from the reference; keep watching.",
        "Drift Detected": "New recordings are clearly different from the reference. Treat model output with caution "
               "and plan new data collection and retraining."},
    "classes": {
        "Changing": "The exercise mix changed. Check with the physiotherapists whether the programme changed; "
                 "if not, the model may be mislabelling."},
    "uncertain": {
        "Changing": "The model declines to answer more often; check recent uploads for unusual movements.",
        "Drift Detected": "The model declines to answer much more often: inputs look unfamiliar. Check brace fit and "
               "recording protocol before trusting results."},
    "sensors": {
        "Changing": "Sensor resistance creeps more than before. Check brace warm-up and fit.",
        "Drift Detected": "Strong sensor creep: the brace fabric or sensors are wearing. Re-calibrate or replace the "
               "brace; let it warm up before recording."},
    "rejections": {
        "Changing": "More uploads are rejected; check the reasons below and the recording instructions.",
        "Drift Detected": "Many uploads are rejected; check the phone app, firmware and recording protocol."},
}


# ---------------------------------------------------------------- statistics (NumPy + math)

def ks_2samp(a, b):
    """Two-sample KS statistic D and asymptotic two-sided p-value (Stephens' correction)."""
    a, b = np.sort(np.asarray(a, float)), np.sort(np.asarray(b, float))
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return float("nan"), float("nan")
    grid = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, grid, side="right") / n
    cdf_b = np.searchsorted(b, grid, side="right") / m
    d = float(np.max(np.abs(cdf_a - cdf_b)))
    en = math.sqrt(n * m / (n + m))
    lam = (en + 0.12 + 0.11 / en) * d
    if lam < 1e-3:
        return d, 1.0
    j = np.arange(1, 101)
    p = 2 * np.sum((-1.0) ** (j - 1) * np.exp(-2 * j ** 2 * lam ** 2))
    return d, float(min(1.0, max(0.0, p)))


def gamma_q(a, x):
    """Regularized upper incomplete gamma Q(a, x) (Numerical Recipes series / continued fraction)."""
    if x <= 0:
        return 1.0
    log_front = -x + a * math.log(x) - math.lgamma(a)
    if x < a + 1:
        term = total = 1.0 / a
        ap = a
        for _ in range(1000):
            ap += 1
            term *= x / ap
            total += term
            if abs(term) < abs(total) * 1e-15:
                break
        return max(0.0, 1.0 - total * math.exp(log_front))
    tiny = 1e-300
    b, c, d = x + 1 - a, 1 / tiny, 1 / (x + 1 - a)
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = tiny if abs(d) < tiny else d
        c = b + an / c
        c = tiny if abs(c) < tiny else c
        d = 1 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-15:
            break
    return min(1.0, math.exp(log_front) * h)


def chi_square_homogeneity(reference_counts, current_counts):
    """Chi-square test that two count vectors come from the same class distribution."""
    table = np.array([reference_counts, current_counts], dtype=float)
    table = table[:, table.sum(axis=0) > 0]
    if table.shape[1] < 2 or np.any(table.sum(axis=1) == 0):
        return {"statistic": None, "dof": 0, "p_value": None, "min_expected": None}
    expected = table.sum(axis=1, keepdims=True) * table.sum(axis=0, keepdims=True) / table.sum()
    statistic = float(np.sum((table - expected) ** 2 / expected))
    dof = table.shape[1] - 1
    return {"statistic": statistic, "dof": dof, "p_value": gamma_q(dof / 2, statistic / 2),
            "min_expected": float(expected.min())}


def psi(reference, current, bins=10, floor=1e-4):
    """Population stability index over the reference deciles (0 = same; > 0.25 = large shift)."""
    reference, current = np.asarray(reference, float), np.asarray(current, float)
    if len(reference) == 0 or len(current) == 0:
        return float("nan")
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)[1:-1]))
    share = [np.bincount(np.searchsorted(edges, values, side="right"), minlength=len(edges) + 1) / len(values)
             for values in (reference, current)]
    r, c = (np.clip(s, floor, None) for s in share)
    return float(np.sum((c - r) * np.log(c / r)))


def auc(scores, labels):
    """Area under the ROC curve via average ranks (ties share their rank)."""
    scores, labels = np.asarray(scores, float), np.asarray(labels, bool)
    n_pos, n_neg = labels.sum(), (~labels).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores))
    sorted_scores = scores[order]
    start = 0
    for end in range(1, len(scores) + 1):
        if end == len(scores) or sorted_scores[end] != sorted_scores[start]:
            ranks[order[start:end]] = (start + end + 1) / 2
            start = end
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def fit_logistic(x, y, l2=0.01, rate=0.5, steps=400):
    """Class-balanced L2 logistic regression by gradient descent (Lesson 4), on standardised x."""
    n, d = x.shape
    weight = np.where(y == 1, 0.5 / max(y.mean(), 1e-12), 0.5 / max(1 - y.mean(), 1e-12))
    w, b = np.zeros(d), 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-np.clip(x @ w + b, -30, 30)))
        g = weight * (p - y) / n
        w -= rate * (x.T @ g + l2 * w)
        b -= rate * g.sum()
    return w, b


def standardise(train, *others):
    mean, std = train.mean(axis=0), train.std(axis=0)
    std = np.where(std > 1e-12, std, 1.0)
    return [(values - mean) / std for values in (train, *others)]


def split_masks(n_reference, n_current, rng, permutations=PERMUTATIONS):
    """Rows of booleans over recordings (True = 'current'). Row 0 is the observed split."""
    n = n_reference + n_current
    observed = np.zeros(n, bool)
    observed[n_reference:] = True
    if math.comb(n, n_current) <= EXACT_LIMIT:
        rows = [observed]
        for chosen in itertools.combinations(range(n), n_current):
            mask = np.zeros(n, bool)
            mask[list(chosen)] = True
            if not np.array_equal(mask, observed):
                rows.append(mask)
        return np.array(rows), True
    rows = [observed] + [rng.permutation(observed) for _ in range(permutations)]
    return np.array(rows), False


def shuffle_p(statistics):
    """Share of splits (observed included) with a statistic at least as large as the observed one."""
    statistics = np.asarray(statistics, float)
    return float(np.mean(statistics >= statistics[0] - 1e-12))


def ks_d_under_splits(values, segment_mask, chunk=500):
    """KS D between 'current' and 'reference' segments, for every split (vectorised over splits)."""
    order = np.argsort(values, kind="mergesort")
    ordered = values[order]
    ends = np.flatnonzero(np.r_[ordered[1:] != ordered[:-1], True])  # last index of each tie group
    out = np.empty(len(segment_mask))
    for start in range(0, len(segment_mask), chunk):
        block = segment_mask[start:start + chunk][:, order]
        n_cur = block.sum(axis=1)
        n_ref = block.shape[1] - n_cur
        cum_cur = np.cumsum(block, axis=1, dtype=np.int32)[:, ends]
        cum_ref = (ends + 1)[None, :] - cum_cur
        with np.errstate(invalid="ignore", divide="ignore"):
            gap = np.abs(cum_cur / n_cur[:, None] - cum_ref / n_ref[:, None])
        out[start:start + chunk] = np.nan_to_num(gap).max(axis=1)
    return out


# ---------------------------------------------------------------- running the app's pipeline

def runtime_settings(allow_test_release):
    """The app's default parsing limits, without needing a signing secret."""
    values = {f.name: f.default for f in dataclasses.fields(Settings) if f.default is not dataclasses.MISSING}
    values["allow_test_release"] = allow_test_release
    return SimpleNamespace(**values)


class InputError(RuntimeError):
    """The model release or the input folders could not be used (exit code 2)."""


def csv_files(paths):
    files = []
    for path in map(Path, paths):
        files.extend(sorted(path.glob("*.csv")) if path.is_dir() else [path])
    if not files:
        raise InputError(f"No CSV files found in: {', '.join(map(str, paths))}")
    return files


def baseline_slope(time, z):
    """Slope (% of rest level per minute) of each channel's resting baseline over the recording.

    The signal is first smoothed (CREEP_SMOOTH_S moving average) so sensor noise does not pull the
    baseline down. The baseline is then the 5th percentile of each CREEP_BLOCK_S block (the sensor's
    lowest, resting values), so exercise in between does not count as creep. Least-squares line
    through the blocks.
    """
    width = max(1, int(round(CREEP_SMOOTH_S / max(np.median(np.diff(time)), 1e-9))))
    if len(z) > width:
        padded = np.vstack([np.repeat(z[:1], width // 2, axis=0), z, np.repeat(z[-1:], width - 1 - width // 2, axis=0)])
        cum = np.cumsum(np.vstack([np.zeros((1, z.shape[1])), padded]), axis=0)
        z = (cum[width:] - cum[:-width]) / width
    edges = np.arange(0.0, time[-1] + CREEP_BLOCK_S, CREEP_BLOCK_S)
    centres, lows = [], []
    for start, end in zip(edges[:-1], edges[1:]):
        inside = (time >= start) & (time < end)
        if inside.sum() >= 10:
            centres.append(time[inside].mean() / 60)
            lows.append(np.percentile(z[inside], 5, axis=0))
    if len(centres) < 3:
        return [0.0] * z.shape[1]
    t = np.array(centres) - np.mean(centres)
    lows = np.array(lows)
    return ((t @ (lows - lows.mean(axis=0))) / (t @ t)).tolist()


def sensor_health(recording, calibration_s):
    """Creep (%/min), rest noise (% of rest level) and rest level per knee and channel."""
    sides = {}
    for side, stream in recording.streams.items():
        time, z = stream["time"], stream["z"]
        minutes = time[-1] / 60
        sides[side] = {
            "creep_pct_per_min": baseline_slope(time, z),
            "rest_noise_pct": np.std(z[time <= calibration_s], axis=0).tolist(),
            "rest_level_ohm": np.asarray(stream["r0"], float).tolist(),
            "minutes": float(minutes)}
    creep = [value for side in sides.values() for value in side["creep_pct_per_min"]]
    noise = [value for side in sides.values() for value in side["rest_noise_pct"]]
    return {"sides": sides, "creep": float(np.median(creep)), "noise": float(np.median(noise))}


def analyse(files, bundle, settings, segment_kind="all"):
    """Features, labels and sensor health per usable recording; rejected files are counted by reason."""
    calibration_s = float(bundle["preprocessing"]["calibration_window_s"])
    features, labels, owner, recordings, rejected = [], [], [], [], {}
    for path in files:
        try:
            recording = validate_and_segment(path, bundle["preprocessing"], settings)
            batch = extract_features(recording, bundle["preprocessing"])
            predictions = predict_batch(batch, bundle)
        except AppError as error:
            rejected[error.code] = rejected.get(error.code, 0) + 1
            continue
        index = len(recordings)
        recordings.append({"file": Path(path).name, **sensor_health(recording, calibration_s)})
        for values, row in zip(batch.values, predictions):
            if segment_kind != "all" and row["segment_kind"] != segment_kind:
                continue
            features.append(values)
            labels.append(row["exercise"]["label"] if row["exercise"]["status"] == "predicted" else None)
            owner.append(index)
    matrix = np.array(features, dtype=float).reshape((-1, len(FEATURES)))
    return {"files": len(files), "rejected_files": rejected, "features": matrix, "labels": labels,
            "recording_of_segment": np.array(owner, dtype=int), "recordings": recordings}


# ---------------------------------------------------------------- the six checks

def level_of(value, changing, drift):
    if value is None or value != value:
        return "Stable"
    return "Drift Detected" if value >= drift else "Changing" if value >= changing else "Stable"


def worst(levels):
    return max(levels, key=LEVELS.index, default="Stable")


def domain_check(x, is_current, recording_of_segment, folds=5):
    """Grouped cross-validated AUC of 'is this segment from the current set?' plus the top features."""
    recordings_cur = np.unique(recording_of_segment[is_current])
    recordings_ref = np.unique(recording_of_segment[~is_current])
    k = min(folds, len(recordings_cur), len(recordings_ref))
    if k < 2:
        return {"auc": None, "top_features": [], "level": "Stable"}
    fold_of = {}
    for group in (recordings_ref, recordings_cur):
        for position, recording in enumerate(group):
            fold_of[int(recording)] = position % k
    segment_fold = np.array([fold_of[int(r)] for r in recording_of_segment])
    y = is_current.astype(float)
    scores = np.empty(len(y))
    for fold in range(k):
        test = segment_fold == fold
        train_x, test_x = standardise(x[~test], x[test])
        w, b = fit_logistic(train_x, y[~test])
        scores[test] = test_x @ w + b
    score = auc(scores, is_current)
    (all_x,) = standardise(x)
    w, _ = fit_logistic(all_x, y)
    top = [{"feature": FEATURES[i], "direction": "higher" if w[i] > 0 else "lower", "weight": float(w[i])}
           for i in np.argsort(-np.abs(w))[:3]]
    return {"auc": score, "top_features": top, "level": level_of(score, AUC_CHANGING, AUC_DRIFT)}


def compare(reference, current, alpha=ALPHA, permutations=PERMUTATIONS, seed=SEED):
    rng = np.random.default_rng(seed)
    n_ref_rec, n_cur_rec = len(reference["recordings"]), len(current["recordings"])
    n_ref, n_cur = len(reference["labels"]), len(current["labels"])
    enough = (n_ref >= MIN_SEGMENTS and n_cur >= MIN_SEGMENTS
              and n_ref_rec >= MIN_RECORDINGS and n_cur_rec >= MIN_RECORDINGS)
    x = np.vstack([reference["features"], current["features"]])
    labels = list(reference["labels"]) + list(current["labels"])
    owner = np.concatenate([reference["recording_of_segment"], current["recording_of_segment"] + n_ref_rec]) \
        .astype(int)
    is_current = np.r_[np.zeros(n_ref, bool), np.ones(n_cur, bool)]
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "enough_data": enough,
        "reference": {"files": reference["files"], "recordings": n_ref_rec, "segments": n_ref,
                      "rejected_files": reference["rejected_files"]},
        "current": {"files": current["files"], "recordings": n_cur_rec, "segments": n_cur,
                    "rejected_files": current["rejected_files"]},
        "method": {"alpha": alpha, "unit": "recording", "seed": seed,
                   "rules": {"psi": [PSI_CHANGING, PSI_DRIFT], "auc": [AUC_CHANGING, AUC_DRIFT],
                             "creep_pct_per_min": [CREEP_CHANGING, CREEP_DRIFT],
                             "uncertain_rise_act": UNCERTAIN_DRIFT_RISE, "rejected_rise": [REJECT_CHANGING, REJECT_DRIFT],
                             "min_recordings": MIN_RECORDINGS, "min_segments": MIN_SEGMENTS}},
    }

    # Shuffle whole recordings; row 0 is the observed split.
    rec_masks, exact = split_masks(n_ref_rec, n_cur_rec, rng, permutations)
    seg_masks = rec_masks[:, owner] if len(owner) else np.zeros((len(rec_masks), 0), bool)
    report["method"].update(splits=int(len(rec_masks)), exact=exact)

    # 1. Features one at a time
    d_splits = np.column_stack([ks_d_under_splits(x[:, i], seg_masks) for i in range(len(FEATURES))]) \
        if n_ref and n_cur else np.zeros((len(rec_masks), len(FEATURES)))
    max_d = d_splits.max(axis=1)
    feature_rows = []
    for index, name in enumerate(FEATURES):
        ref, cur = reference["features"][:, index], current["features"][:, index]
        d_obs = float(d_splits[0, index])
        p_value = float(np.mean(max_d >= d_obs - 1e-12)) if n_ref and n_cur else None
        stability = psi(ref, cur)
        significant = bool(enough and p_value is not None and p_value < alpha)
        level = level_of(stability, PSI_CHANGING, PSI_DRIFT) if significant else "Stable"
        feature_rows.append({
            "feature": name, "ks_d": d_obs, "p_value": p_value, "psi": stability,
            "reference_median": float(np.median(ref)) if len(ref) else None,
            "current_median": float(np.median(cur)) if len(cur) else None,
            "significant": significant, "level": level})
    moved = sorted((r for r in feature_rows if r["level"] != "Stable"), key=lambda r: -r["psi"])
    report["features"] = feature_rows
    report["drifted_features"] = [r["feature"] for r in moved]

    # 2. Features all together
    domain = domain_check(x, is_current, owner) if enough else {"auc": None, "top_features": [], "level": "Stable"}
    report["domain"] = domain

    # 3. Predicted exercise mix
    # Counts per recording first, so each shuffle is a small (splits x recordings) product.
    n_rec = n_ref_rec + n_cur_rec
    onehot = np.array([[label == name for name in CLASSES] for label in labels], float).reshape(-1, len(CLASSES))
    per_recording = np.zeros((n_rec, len(CLASSES)))
    np.add.at(per_recording, owner, onehot)
    split_weights = rec_masks.astype(float)
    totals = per_recording.sum(axis=0)
    cur_counts = split_weights @ per_recording
    ref_counts = totals[None, :] - cur_counts
    chi_splits = []
    for ref_row, cur_row in zip(ref_counts, cur_counts):
        chi_splits.append(chi_square_homogeneity(ref_row, cur_row)["statistic"] or 0.0)
    chi = chi_square_homogeneity(ref_counts[0], cur_counts[0])
    chi["p_value_shuffle"] = shuffle_p(chi_splits) if chi["statistic"] is not None else None
    chi["level"] = "Changing" if enough and chi["p_value_shuffle"] is not None and chi["p_value_shuffle"] < alpha \
        else "Stable"
    report["predicted_classes"] = {"classes": CLASSES, "reference": [int(v) for v in ref_counts[0]],
                                   "current": [int(v) for v in cur_counts[0]], **chi}

    # 4. "Uncertain" rate (one-sided: only a rise matters)
    abstained, segments = np.zeros(n_rec), np.zeros(n_rec)
    np.add.at(abstained, owner, np.array([label is None for label in labels], float))
    np.add.at(segments, owner, 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        cur_rate = (split_weights @ abstained) / (split_weights @ segments)
        ref_rate = ((1 - split_weights) @ abstained) / ((1 - split_weights) @ segments)
    rise = np.nan_to_num(cur_rate - ref_rate)
    p_uncertain = shuffle_p(rise)
    significant = enough and p_uncertain < alpha
    report["abstention"] = {
        "reference_rate": float(ref_rate[0]) if n_ref else None, "current_rate": float(cur_rate[0]) if n_cur else None,
        "p_value": p_uncertain,
        "level": ("Drift Detected" if rise[0] >= UNCERTAIN_DRIFT_RISE else "Changing") if significant else "Stable"}

    # 5. Sensor health (per recording; two-sided on creep)
    creep = np.array([r["creep"] for r in reference["recordings"] + current["recordings"]])
    if len(creep) and n_ref_rec and n_cur_rec:
        creep_gap = np.array([np.median(creep[m]) - np.median(creep[~m]) for m in rec_masks])
        p_creep = shuffle_p(np.abs(creep_gap))
        change = float(creep_gap[0])
    else:
        p_creep, change = None, 0.0
    creep_level = level_of(abs(change), CREEP_CHANGING, CREEP_DRIFT) if enough and p_creep is not None \
        and p_creep < alpha else "Stable"

    def summary(recordings):
        if not recordings:
            return {"creep_pct_per_min": None, "rest_noise_pct": None, "rest_level_ohm": {}}
        levels = {}
        for c, channel in enumerate(CHANNELS):
            levels[channel] = float(np.median([s["rest_level_ohm"][c] for r in recordings for s in r["sides"].values()]))
        return {"creep_pct_per_min": float(np.median([r["creep"] for r in recordings])),
                "rest_noise_pct": float(np.median([r["noise"] for r in recordings])), "rest_level_ohm": levels}

    report["sensors"] = {
        "reference": summary(reference["recordings"]), "current": summary(current["recordings"]),
        "creep_change_pct_per_min": change, "p_value": p_creep, "level": creep_level,
        "recordings": [{"set": "reference", "file": r["file"], "creep": r["creep"], "noise": r["noise"]}
                       for r in reference["recordings"]] +
                      [{"set": "current", "file": r["file"], "creep": r["creep"], "noise": r["noise"]}
                       for r in current["recordings"]]}

    # 6. Rejected uploads
    def rejected_rate(side):
        return sum(side["rejected_files"].values()) / side["files"] if side["files"] else 0.0

    reject_rise = rejected_rate(current) - rejected_rate(reference)
    report["rejections"] = {"reference_rate": rejected_rate(reference), "current_rate": rejected_rate(current),
                            "level": level_of(reject_rise, REJECT_CHANGING, REJECT_DRIFT)}

    # Verdict
    a, s, rj = report["abstention"], report["sensors"], report["rejections"]
    score = domain["auc"]
    checks = [
        ("features", "Signal measurements", worst(r["level"] for r in feature_rows),
         f"{len(moved)} of {len(FEATURES)} measurements changed"
         + (f" (most: {', '.join(r['feature'] for r in moved[:3])})" if moved else "")),
        ("domain", "Overall similarity", domain["level"],
         "not enough data" if score is None else
         {"Stable": "old and new recordings look alike", "Changing": "new recordings look a little different",
          "Drift Detected": "new recordings are easy to tell apart from old ones"}[domain["level"]]
         + f" (score {score:.2f}; 0.5 = identical, 1 = completely different)"),
        ("classes", "Exercise mix", chi["level"],
         "a different mix of exercises" if chi["level"] != "Stable" else "the same mix of exercises"),
        ("uncertain", "Model unsure", a["level"],
         f"model unsure on {fmt_pct(a['reference_rate'])} -> {fmt_pct(a['current_rate'])} of movements"),
        ("sensors", "Sensor health", s["level"],
         ("sensors stable" if s["level"] == "Stable" else
          f"sensor creep changed by {s['creep_change_pct_per_min']:+.1f} % per minute")
         + f" (creep {fmt(s['reference']['creep_pct_per_min'], 2)} -> {fmt(s['current']['creep_pct_per_min'], 2)}"
         " %/min)"),
        ("rejections", "Rejected uploads", rj["level"],
         f"{fmt_pct(rj['reference_rate'])} -> {fmt_pct(rj['current_rate'])} of uploads rejected"),
    ]
    report["checks"] = [{"key": key, "name": name, "level": level, "headline": headline,
                         "action": ACTIONS[key].get(level, "No action needed.")} for key, name, level, headline in checks]
    report["verdict"] = worst(c["level"] for c in report["checks"]) if enough else "Not enough data"
    report["drift_detected"] = report["verdict"] == "Drift Detected"
    report["summary"] = plain_summary(report)
    return report


def plain_summary(report):
    """One or two plain sentences for the top of the report and the app's Monitoring tab."""
    verdict = report["verdict"]
    if verdict in ("Stable", "Not enough data"):
        return VERDICT_TEXT[verdict]
    flagged = [c for c in report["checks"] if c["level"] != "Stable"]
    first = next((c for c in flagged if c["level"] == "Drift Detected"), flagged[0])
    names = ", ".join(c["name"].lower() for c in flagged)
    return f"{len(flagged)} of {len(report['checks'])} checks raised an alert ({names}). First step: {first['action']}"


# ---------------------------------------------------------------- output

def fmt(value, digits=4):
    if value is None or (isinstance(value, float) and value != value):
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


def fmt_pct(value):
    return "n/a" if value is None or value != value else f"{100 * value:.1f}%"


VERDICT_TEXT = {
    "Stable": "No drift: new recordings look like the reference.",
    "Changing": "Small changes: keep watching, no action yet.",
    "Drift Detected": "New recordings differ in a way that matters. Act now.",
    "Not enough data": f"Not enough data: each set needs at least {MIN_RECORDINGS} recordings "
                       f"and {MIN_SEGMENTS} segments.",
}


def summary_text(report, release_id):
    lines = [f"Drift check, model release {release_id}"]
    if report.get("title"):
        lines.append(report["title"])
    for name in ("reference", "current"):
        side = report[name]
        lines.append(f"{name.capitalize():9}  {side['recordings']} recordings, {side['segments']} segments "
                     f"from {side['files']} files (rejected: {side['rejected_files'] or 'none'})")
    for check in report["checks"]:
        lines.append(f"  [{check['level']:14}] {check['name']}: {check['headline']}")
    lines.append(f"VERDICT: {report['verdict']} - {VERDICT_TEXT[report['verdict']]}")
    return "\n".join(lines)


COLOURS = {"Stable": ("#1b6e1b", "#e3f4e3"), "Changing": ("#8a5a00", "#fff1d6"), "Drift Detected": ("#b00020", "#fde2e2"),
           "Not enough data": ("#555", "#eee")}


def badge(level):
    fg, bg = COLOURS[level]
    return f'<span class="badge" style="color:{fg};background:{bg};border-color:{fg}">{html.escape(level)}</span>'


def bar(value, maximum, colour):
    width = 0 if value is None or value != value else max(0.0, min(1.0, value / maximum)) * 100
    return f'<div class="bar"><div style="width:{width:.1f}%;background:{colour}"></div></div>'


def creep_strip(recordings):
    """Inline SVG: one dot per recording, reference row above, current row below."""
    if not recordings:
        return ""
    values = [r["creep"] for r in recordings]
    low, high = min(values + [0.0]), max(values + [CREEP_DRIFT])
    span = high - low or 1.0

    def px(v):
        return 140 + 560 * (v - low) / span

    parts = ['<svg viewBox="0 0 720 110" width="100%" role="img" aria-label="Creep per recording">',
             f'<line x1="{px(0):.1f}" y1="10" x2="{px(0):.1f}" y2="85" stroke="#999" stroke-dasharray="3 3"/>']
    for row, (name, colour) in enumerate([("reference", "#6b7280"), ("current", "#1f4fd8")]):
        y = 30 + 40 * row
        parts.append(f'<text x="8" y="{y + 4}" font-size="13" fill="#333">{name}</text>')
        for r in recordings:
            if r["set"] == name:
                parts.append(f'<circle cx="{px(r["creep"]):.1f}" cy="{y}" r="5" fill="{colour}" fill-opacity=".7">'
                             f'<title>{html.escape(r["file"])}: {r["creep"]:.2f} %/min</title></circle>')
    for tick in np.linspace(low, high, 5):
        parts.append(f'<text x="{px(tick):.1f}" y="104" font-size="11" text-anchor="middle" fill="#555">'
                     f'{tick:.1f}</text>')
    parts.append("</svg>")
    return "".join(parts)


def html_report(report, release_id):
    e = html.escape
    verdict = report["verdict"]
    fg, bg = COLOURS[verdict]
    cards = "".join(
        f'<div class="card" style="border-color:{COLOURS[c["level"]][0]}"><div class="card-head">{badge(c["level"])}'
        f'<b>{e(c["name"])}</b></div><p>{e(c["headline"])}</p></div>' for c in report["checks"])
    actions = "".join(f"<li><b>{e(c['name'])}:</b> {e(c['action'])}</li>" for c in report["checks"] if c["level"] != "Stable")
    actions_html = f"<h2>What to do</h2><ul>{actions}</ul>" if actions and verdict != "Not enough data" else ""
    feature_rows = "".join(
        f"<tr><td>{e(r['feature'])}</td><td>{fmt(r['reference_median'])}</td><td>{fmt(r['current_median'])}</td>"
        f"<td>{fmt(r['ks_d'], 3)}</td><td>{bar(r['psi'], 0.5, COLOURS[r['level']][0])}{fmt(r['psi'], 3)}</td>"
        f"<td>{fmt(r['p_value'], 3)}</td><td>{badge(r['level'])}</td></tr>"
        for r in sorted(report["features"], key=lambda r: -(r["psi"] if r["psi"] == r["psi"] else 0)))
    d = report["domain"]
    top = ", ".join(f"{e(t['feature'])} ({t['direction']} in new data)" for t in d["top_features"]) or "n/a"
    chi = report["predicted_classes"]
    ref_total, cur_total = max(sum(chi["reference"]), 1), max(sum(chi["current"]), 1)
    class_rows = "".join(
        f"<tr><td>{e(name)}</td><td>{bar(r / ref_total, 1, '#6b7280')}{r} ({fmt_pct(r / ref_total)})</td>"
        f"<td>{bar(c / cur_total, 1, '#1f4fd8')}{c} ({fmt_pct(c / cur_total)})</td></tr>"
        for name, r, c in zip(chi["classes"], chi["reference"], chi["current"]))
    ab, sensors, rej = report["abstention"], report["sensors"], report["rejections"]
    sensor_rows = "".join(
        f"<tr><td>{name}</td><td>{fmt(sensors[name]['creep_pct_per_min'], 3)}</td>"
        f"<td>{fmt(sensors[name]['rest_noise_pct'], 3)}</td>"
        f"<td>{' / '.join(fmt(v, 4) for v in sensors[name]['rest_level_ohm'].values()) or 'n/a'}</td></tr>"
        for name in ("reference", "current"))
    method = report["method"]
    splits = f"{method['splits']} {'(every possible split)' if method['exact'] else 'random shuffles'}"
    note = f'<p class="note">{e(report["note"])}</p>' if report.get("note") else ""
    title = e(report.get("title") or "Knee brace drift report")
    duplicates = report["current"].get("skipped_in_reference", 0)
    skipped = f" · {duplicates} current file(s) left out because they are also in the reference" if duplicates else ""
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<style>body{{font-family:system-ui,-apple-system,Segoe UI,sans-serif;margin:0;background:#f6f7f9;color:#1d1d1f}}
main{{max-width:1000px;margin:0 auto;padding:1.5rem 1rem 3rem}}h1{{margin:.2rem 0 .3rem;font-size:1.6rem}}h2{{margin-top:2rem;font-size:1.2rem}}
.meta{{color:#555;font-size:.9rem}}.verdict{{border:2px solid {fg};background:{bg};color:{fg};border-radius:10px;padding:1rem 1.2rem;margin:1rem 0;font-size:1.25rem;font-weight:700}}
.verdict small{{display:block;font-weight:400;font-size:.95rem;color:#333;margin-top:.3rem}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,280px),1fr));gap:.8rem}}
.card{{background:#fff;border:1px solid;border-left-width:5px;border-radius:8px;padding:.7rem .9rem}}.card p{{margin:.4rem 0 0;color:#333;font-size:.92rem}}
.card-head{{display:flex;gap:.5rem;align-items:center}}.badge{{display:inline-block;border:1px solid;border-radius:999px;padding:0 .55rem;font-size:.75rem;font-weight:700}}
table{{border-collapse:collapse;width:100%;background:#fff;font-size:.88rem}}td,th{{border:1px solid #ddd;padding:.3rem .5rem;text-align:left;vertical-align:middle}}th{{background:#f0f1f3}}
.scroll{{overflow-x:auto}}.bar{{display:inline-block;width:90px;height:9px;background:#eceef1;border-radius:4px;margin-right:.4rem;vertical-align:middle}}.bar div{{height:100%;border-radius:4px}}
details.tech{{margin-top:2rem;background:#fff;border:1px solid #ddd;border-radius:8px;padding:.6rem 1rem}}details.tech summary{{cursor:pointer;font-weight:700}}
.note{{background:#fff7e0;border:1px solid #e3c46b;border-radius:6px;padding:.5rem .8rem}}.explain{{color:#444;font-size:.92rem}}</style></head><body><main>
<h1>{title}</h1>
<p class="meta">Model release <code>{e(str(release_id))}</code> · generated {e(report['generated_at'])} ·
reference {report['reference']['recordings']} recordings ({report['reference']['segments']} segments) ·
current {report['current']['recordings']} recordings ({report['current']['segments']} segments){skipped}</p>{note}
<div class="verdict">{e(verdict)}<small>{e(report.get("summary") or VERDICT_TEXT[verdict])}</small></div>
<div class="grid">{cards}</div>{actions_html}
<details class="tech"><summary>Technical details: the statistics behind each check</summary>
<h2>How the tests decide</h2>
<p class="explain">Every test asks one question: <b>if we randomly reshuffled which recordings count as "reference" and
which as "current", how often would chance alone give a difference this big?</b> If that happens less than
{method['alpha']:.0%} of the time, the difference is real. Whole recordings are shuffled, never single repetitions,
because repetitions from one recording share its calibration and are not independent. Splits used: {splits}.
A real difference only raises an alert when it is also large enough to matter (rules at the bottom).</p>
<h2>1. Signal measurements, one at a time</h2>
<p class="explain">PSI measures how much a feature's distribution moved (under 0.1 stable, 0.1-0.25 changing, over 0.25 drift).
KS D is the largest gap between the two distributions (0 = identical, 1 = no overlap). The p-value is corrected for
testing 22 features at once.</p>
<div class="scroll"><table><tr><th>Feature</th><th>Reference median</th><th>Current median</th><th>KS D</th><th>PSI</th><th>p-value</th><th>Level</th></tr>{feature_rows}</table></div>
<h2>2. Overall similarity (all measurements together) {badge(d['level'])}</h2>
<p class="explain">A logistic regression (our own NumPy code) tries to tell reference from current, tested on recordings
it did not train on. AUC 0.5 = it cannot tell them apart (no drift); 1.0 = always can.</p>
<p>AUC: <b>{fmt(d['auc'], 3)}</b> {bar(None if d['auc'] is None else d['auc'] - 0.5, 0.5, COLOURS[d['level']][0])}
("Changing" from {AUC_CHANGING}, "Drift Detected" from {AUC_DRIFT}). Features that separate them most: {top}.</p>
<h2>3. Exercise mix {badge(chi['level'])}</h2>
<div class="scroll"><table><tr><th>Class</th><th>Reference</th><th>Current</th></tr>{class_rows}</table></div>
<p class="explain">Chi-square = {fmt(chi['statistic'])}; shuffle p = {fmt(chi['p_value_shuffle'], 3)}. A changed mix can be
genuine (a new exercise programme), so it can only raise "Changing".</p>
<h2>4. Model unsure {badge(ab['level'])}</h2>
<p>Share of segments where the model declined to answer: reference {fmt_pct(ab['reference_rate'])}, current
{fmt_pct(ab['current_rate'])}; shuffle p (rise only) = {fmt(ab['p_value'], 3)}. A rise of {100 * UNCERTAIN_DRIFT_RISE:.0f} percentage points or more
raises "Drift Detected".</p>
<h2>5. Sensor health {badge(sensors['level'])}</h2>
<p class="explain">Creep = how fast each sensor's resting baseline (its lowest values in each {CREEP_BLOCK_S:.0f} s block)
rises during a recording, in % of the starting rest level per minute (fabric warming or wear). One dot per
recording. Recordings differ in their own baseline, so the check compares the change between the two sets.</p>
{creep_strip(sensors['recordings'])}
<div class="scroll"><table><tr><th>Set</th><th>Median creep (%/min)</th><th>Median rest noise (% of rest level)</th><th>Median rest level, lateral / central / medial (ohm)</th></tr>{sensor_rows}</table></div>
<p>Change in median creep: <b>{fmt(sensors['creep_change_pct_per_min'], 3)} %/min</b>, shuffle p = {fmt(sensors['p_value'], 3)}
("Changing" from {CREEP_CHANGING}, "Drift Detected" from {CREEP_DRIFT}). Rest levels differ between braces and are shown for information only.</p>
<h2>6. Rejected uploads {badge(rej['level'])}</h2>
<p>Reference {fmt_pct(rej['reference_rate'])} ({e(json.dumps(report['reference']['rejected_files']))}),
current {fmt_pct(rej['current_rate'])} ({e(json.dumps(report['current']['rejected_files']))}).</p>
<h2>Alert rules</h2>
<p class="explain">Thresholds ("Changing" / "Drift Detected"), set in advance, not tuned to any scenario: PSI {PSI_CHANGING}/{PSI_DRIFT}; AUC {AUC_CHANGING}/{AUC_DRIFT};
creep change {CREEP_CHANGING}/{CREEP_DRIFT} %/min; "uncertain" rise ≥ {100 * UNCERTAIN_DRIFT_RISE:.0f} points for "Drift Detected"; rejected-file rise
{100 * REJECT_CHANGING:.0f}/{100 * REJECT_DRIFT:.0f} points; significance level {method['alpha']}; at least {MIN_RECORDINGS} recordings and
{MIN_SEGMENTS} segments per set. Verdict = the most severe check. NumPy only; seed {method['seed']}.</p>
</details>
</main></body></html>"""


def run(reference_paths, current_paths, release, *, segment_kind="all", alpha=ALPHA, permutations=PERMUTATIONS,
        seed=SEED, allow_test_release=False, title=None, note=None, series=None, period=None, demo=False, cache=None):
    """Load the release, analyse both sets (cached by file list) and compare them.

    Current files that are byte-identical to a reference file are left out (and counted): comparing a
    recording with itself would make the two sets look more alike than they are.
    """
    settings = runtime_settings(allow_test_release)
    try:
        bundle = admit_release(Path(release), settings, smoke=False)
    except Exception as error:  # noqa: BLE001  the app refuses the same release
        raise InputError(f"Cannot load an approved model release from {release}: {error}") from error
    cache = {} if cache is None else cache

    def load(files):
        key = (tuple(map(str, files)), segment_kind)
        if key not in cache:
            cache[key] = analyse(files, bundle, settings, segment_kind)
        return cache[key]

    reference_files, current_files = csv_files(reference_paths), csv_files(current_paths)
    reference_hashes = {hashlib.sha256(path.read_bytes()).hexdigest() for path in reference_files}
    kept = [path for path in current_files if hashlib.sha256(path.read_bytes()).hexdigest() not in reference_hashes]
    if not kept:
        raise InputError("Every current file is also in the reference set; nothing new to compare.")
    report = compare(load(reference_files), load(kept), alpha, permutations, seed)
    report["current"]["skipped_in_reference"] = len(current_files) - len(kept)
    report.update(model_bundle_version=bundle["bundle_id"], title=title, note=note, series=series, period=period,
                  demo=bool(demo))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--release", required=True, help="Approved model release folder (same as the app's release/)")
    parser.add_argument("--reference", nargs="+", required=True, help="Reference CSV files or folders")
    parser.add_argument("--current", nargs="+", required=True, help="Current CSV files or folders")
    parser.add_argument("--segment-kind", choices=["all", "repetition_candidate", "background_window"], default="all")
    parser.add_argument("--alpha", type=float, default=ALPHA)
    parser.add_argument("--permutations", type=int, default=PERMUTATIONS, help="Random shuffles (default 1999)")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--title", help="Report title, e.g. the scenario name")
    parser.add_argument("--note", help="A note shown at the top of the report, e.g. 'SIMULATED data'")
    parser.add_argument("--series", help="Group name for regular checks, e.g. 'Weekly uploads'; the app shows them as a timeline")
    parser.add_argument("--period", help="This check's place in the series, e.g. 'Week 49'")
    parser.add_argument("--json", help="Write the full report as JSON")
    parser.add_argument("--html", help="Write a self-contained HTML report")
    parser.add_argument("--allow-test-release", action="store_true", help=argparse.SUPPRESS)  # tests and demos only
    args = parser.parse_args(argv)
    try:
        report = run(args.reference, args.current, args.release, segment_kind=args.segment_kind, alpha=args.alpha,
                     permutations=args.permutations, seed=args.seed, allow_test_release=args.allow_test_release,
                     title=args.title, note=args.note, series=args.series, period=args.period)
    except InputError as error:
        print(error, file=sys.stderr)
        return 2
    print(summary_text(report, report["model_bundle_version"]))
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.html:
        Path(args.html).write_text(html_report(report, report["model_bundle_version"]), encoding="utf-8")
    return 1 if report["drift_detected"] else 0


if __name__ == "__main__":
    sys.exit(main())
