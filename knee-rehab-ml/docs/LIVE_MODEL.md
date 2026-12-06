# The live guess: a sliding-window classifier for the Bluetooth stream

The deployed model ([APP_MODEL.md](APP_MODEL.md)) labels a whole repetition once it has ended. Its rep finder waits
for 1.6 s of stillness, so a label appears about 2 s after the rep. That suits a session report, but not a screen
that should react while the patient moves. This second model gives a **running guess**, the way live
computer-vision demos do: every 0.1 s it looks at the last few seconds of one knee's three textile channels and
says what is happening now.

| | Rep-level model (deployed) | Live guess (this model) |
|---|---|---|
| Input | one finished repetition, found by the rep finder | the last W seconds of signal, every 0.1 s |
| Answer appears | about 2 s after the rep ends | while the rep is still going (results below) |
| Classes | heel slide, seated knee extension, sit-to-stand, none | the same four |
| Normalisation | features z-scored within the whole upload | only % change from R0 (the first still second), so it works from the first rep |
| Severity, flexion | yes (separate heads) | no: exercise only |

Code: [`src/kneeml/live_window.py`](../src/kneeml/live_window.py) (features, exported forest, `LiveClassifier`),
[`scripts/run_live_window.py`](../scripts/run_live_window.py) (training, tuning, test, export),
[`tests/test_live_window.py`](../tests/test_live_window.py). Results: [`reports/live_window/`](../reports/live_window/).
Running it live from the brace: [LIVE_DEMO_SETUP.md](LIVE_DEMO_SETUP.md).

## Data: the same recordings as the deployed build

Each simulated V2.3 session is stitched into one continuous recording per leg by
[`app_recordings.py`](../src/kneeml/app_recordings.py), with the same per-session seeds as the deployed build:
rest (the calibration second) -> ramp -> rep, hold, ramp, hold, rep ... with a walking-like bout after the first
exercise block. Every sample keeps its true label. Splits are by donor group, never by session:

| Split | Sessions | Donor groups | Windows |
|---|---|---|---|
| Train | 300 | P01-P06 | 140,002 (one every 0.5 s) |
| Validation (tuning only) | 30 | P07 | 70,682 (one every 0.1 s) |
| Test (used once) | 30 | P08 | 74,012 (one every 0.1 s, the live rate) |

A window's label is **what is happening at its last sample**: the exercise of the rep it is in, or `none_detected`
for rest, the ramps between reps and walking. That is what a live screen should show "now".

## Features: 27 per window, all causal

The signal is first put in % change from R0 (R0 = median of the first still second, exactly as the app does) and
smoothed with a trailing 0.25 s average (the app's 25-sample smoothing, made causal so it never looks ahead).

| Feature (x3 channels: lateral, central, medial) | What it captures |
|---|---|
| `level` (mean over the window), `now` (latest smoothed value) | where the knee is relative to R0: posture |
| `std`, `range` | how much the knee moved in the window |
| `change` (end minus start) | direction: bending or straightening |
| `mean_abs_velocity`, `velocity_now` (change over the last 0.2 s) | how fast, on average and right now |

| Feature (whole leg) | What it captures |
|---|---|
| `corr_lateral_central`, `corr_lateral_medial`, `corr_central_medial` | how the three channels move together (the exercise's "signature", as in the rep-level model) |
| `activity_now`, `active_fraction` | the rep finder's activity measure (summed % of R0 per s), now and the share of the window above its 15 %/s threshold |
| `seconds_moving` | seconds since the leg was last still for 0.3 s (capped at 10 s): a live stand-in for the rep-level model's `duration_s`, which is only known once a rep ends |

`shape_only` drops `level` and `now` (6 features). Absolute level depends on R0 being taken in the usual posture
and drifts during a session on the real brace, so the drop-out set measures how much the model leans on it.

## Choices, and on what data each was made

All on validation (P07); the test set was used once, after everything was fixed.

| Choice | Searched | Picked | Validation macro-F1 |
|---|---|---|---|
| Window length | 1, 2, 3 s | **2 s** | 1 s: 0.805, 2 s: **0.822**, 3 s: 0.793 |
| Feature set | all 27, shape only (21) | **all** | shape only, 2 s: 0.788 |
| Forest leaf size | 5, 20 | **5** | leaf 20: 0.816 |
| Guesses averaged | 1, 3, 5, 10 (x 0.1 s) | **1** (none) | 3: 0.818, 5: 0.805, 10: 0.745 |

Random forest: our NumPy CART forest (`scratch.RandomForest`), 40 trees, depth at most 25, `sqrt` features per
split, as in the rest of the project. Every row is in [`tuning.csv`](../reports/live_window/tuning.csv).

A 2 s window beats 1 s (too little of the movement) and 3 s (too much of the previous rest). Averaging guesses
smooths the display but delays every change, and the score only counts correctness, so it was not chosen;
see flicker below.

## Results on the test recordings (donor group P08, 30 sessions, 74,012 live guesses)

| Model | Test macro-F1 (4 classes, per guess) |
|---|---|
| **Random forest, 2 s window** | **0.74** [0.73-0.75] (accuracy 0.87) |
| Softmax regression, same features | 0.58 |
| Movement rule (moving -> heel slide, still -> none) | 0.28 |
| Majority (always none) | 0.20 |

Brackets: 95% interval from resampling whole test sessions. It covers session-to-session variation within P08,
not variation between donor groups: validation (P07) scored 0.82, so expect about 0.74-0.82 on a new group.

| Class | Precision | Recall | Most common mistake |
|---|---|---|---|
| Heel slide | 0.60 | 0.86 | |
| Seated knee extension | 0.89 | 0.56 | called none (21%) or heel slide (19%) |
| Sit-to-stand | 0.83 | 0.47 | called heel slide (36%) |
| None (rest, transition, walking) | 0.93 | 0.99 | |

Per repetition (930 test reps):

| | Heel slide | Seated knee extension | Sit-to-stand | All |
|---|---|---|---|---|
| Reps where the right label appears and holds for 0.5 s before the rep ends | 100% | 96% | 70% | 89% |
| Median time from rep start until then | 0.15 s | 0.08 s | 0.43 s | 0.1 s |
| Guesses during the rep that are right | 85% | 76% | 48% | 70% |
| Majority of the rep's guesses right | 100% | 80% | 52% | 78% |

- **Fast**: the right label usually shows within a few tenths of a second of the rep starting, against about 2 s
  after it ends for the rep-level model. The window already holds the movement's start and the posture before it.
- **Less steady near the end of a rep**: right guesses fall to 58% in the last quarter of a rep (figure below), as
  the window fills with the return movement, which looks like the ramps between reps.
- **Sit-to-stand is the weak class**, as in the rep-level model (recall 0.53 there, 0.47 here): it is mostly
  mistaken for a heel slide.
- **Flicker**: the guess changes 47 times a minute against 15 true changes (about 4.6 changes per rep). For a screen,
  show a label only once it has held for a few guesses, or average 3 guesses (validation macro-F1 0.818 against
  0.822: almost free).
- **No difference by severity**: macro-F1 0.74 baseline, 0.75 moderate, 0.73 severe.

![Timeline](../reports/live_window/fig_live_timeline.png)
![By part of the rep](../reports/live_window/fig_live_accuracy_by_rep_phase.png)

### Against the rep-level model on the same test recordings

The two answer different questions, so the numbers are not like for like. The rep-level model scores 0.84 macro-F1
on the 91% of segments it answers (it abstains on the rest) and labels them about 2 s after each rep. The live guess
scores 0.74 over every 0.1 s guess, including the start and end of every rep, and 78% of reps get the right label from
a majority of their guesses. **Use both**: the live guess for the screen during exercise, the rep-level model for the
session record.

## The exported model, and live use gives the same answers

The script exports the forest as plain arrays to `build/live_window/live_window_model.npz`. The file is 3.3 MB and
git-ignored; the script rebuilds it in about 4 minutes. `LiveClassifier` in
[`live_window.py`](../src/kneeml/live_window.py) (NumPy only) takes samples as they arrive and returns a guess every
0.1 s:

- **Same answers as offline.** It keeps the last ~14 s of signal and recomputes the causal features on that buffer.
  [`tests/test_live_window.py`](../tests/test_live_window.py) checks that feeding a stream in 8-sample packets (one
  Bluetooth packet each) gives the same probabilities as the batch evaluation, to 1e-9. The script replays one full
  test recording the same way before exporting, with 100% agreement
  ([`live_check.json`](../reports/live_window/live_check.json)).
- **Speed.** The forest takes about 2.7 ms per guess, at 10 guesses a second per leg.
- **Calibration.** The first second must be still, because it sets R0. It uses the app's check: a coefficient of
  variation of at most 0.1.

How to connect the brace, decode its packets and run this in the web app: [LIVE_DEMO_SETUP.md](LIVE_DEMO_SETUP.md).

## Limits (state these in the report)

- **Simulated data only**, as for the deployed model. The ramps between reps and the walking bout are themselves
  simulated, and a large share of the "none" guesses are those ramps, so the none-class scores are optimistic.
- **Posture features assume a standard R0**: the model leans on where the knee sits relative to R0 (all features
  0.822 against 0.788 without them on validation). On the real brace R0 depends on fit, and the signal drifts by
  20-48% within a session; the simulator adds at most about 1% drift per rep (`nuisance_log_drift_bound` 0.01 in
  the V2.3 config), so the test does not measure this. If this shows up on the real brace,
  `shape_only` is the fallback.
- **One donor group per score**: the P07 to P08 drop (0.82 to 0.74) is the generalisation gap that matters, and two
  groups are too few to pin it down.
- **Exercise only**: no severity or flexion. Those need the whole rep and stay with the rep-level model.
- **Reps come in blocks of one exercise** in the simulated sessions, as in the protocol; the model has not been
  tested on rapid switching between exercises.
