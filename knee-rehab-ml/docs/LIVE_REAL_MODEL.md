# The demo model: two knees, trained on real brace recordings

The model behind the **Live brace** page in the class demo. It is built by
[`scripts/run_live_real.py`](../scripts/run_live_real.py) (about 5 min). Scores are in [`reports/live_real/`](../reports/live_real/).
The feature code and live pipeline are the same as the two-knee simulation model (`kneeml.live_both`): 1 s window, a guess every 0.1 s, 55 features, a random forest with 40 trees and leaf size 5. Only the training data changes.

## Purpose: a proof of concept, shown live

The live demo is a **proof of concept**. It is meant to show that the whole chain works on real hardware, in real time:

1. A knitted brace on each knee streams 6 textile sensors over Bluetooth to an ordinary browser.
2. The browser forwards the stream to the app server.
3. A small classical model (a random forest, no deep learning) names the exercise every 0.1 s, with no recording to upload and no processing afterwards.

It is **not** meant to show how accurate the model would be for any patient. That is a separate question, answered by testing on people the model has never seen (below), and it would need more people and a calibration step before any real use.

## The demo model is personalised to the presenter (on purpose)

A proof of concept only convinces if it works when it is shown. To make it work reliably on stage, the exported demo model is **deliberately fitted to the person who wears the brace in the demo**:

- **Training data.** It is trained on every recording available: 16 study sessions from participants 001–008, plus 14 sessions recorded by the presenter wearing the same brace (the "live" sessions).
  The presenter's sessions cover all the exercises, plus extra sit-to-stand and walking sessions.
- **Memory setting.** The memory setting (how much the shown label leans towards the last exercise) is picked on the presenter's sessions, not on the participants'.

This is a choice made for the demo, not a claim about other people. The two kinds of score are kept apart:

| Question | How it is tested | Score (macro F1, 0.1 s guesses) |
|---|---|---|
| **Does it work for someone new?** (the honest generalisation number) | Leave one person out: trained without any of that person's sessions | **0.70** model alone, 0.79 as shown with the memory |
| **Does it work for the presenter?** (what the demo relies on) | Leave one of the presenter's 7 full-routine sessions out, trained on the rest | **0.82** (0.81–0.89 per session, 0.66 for the one recorded with a looser brace fit) |
| The earlier model, trained on simulated data only | Same person split | 0.24 |

**What the demo shows:**
- The live pipeline works end to end on the real brace.
- Real recordings beat simulation by a wide margin.
- A few sessions from the wearer lift the score from about 0.70 to 0.82.

**What it does not show:** that the demo model would do as well on an audience member. On a new person, expect about 0.70.
In a product, that gap would be closed by a short calibration recording for each new user, with the same pipeline.

The 0.82 is not inflated by memorising one recording. The session being scored is left out of training, and splitting by session gives *lower* scores than splitting by random activity pieces (`split_comparison.csv`, `--splits`).

## Data

| Source | Sessions | Where | Labels |
|---|---|---|---|
| Live | 14 (7 full routines, 7 sit-to-stand / walking only) | `DATA/RealBrace_live/` (git-ignored) | The exercise order is in the file name (e.g. `HSL-HSR-KEL-KER-STS-W`). Movement blocks are matched to it in order, and a session that does not fit its name is left out. |
| Study | 16 (participants 001–008) | `Static4ML` | Task windows from the thigh and shin IMUs. |

Walking, pauses and changes of position all count as `none_detected`.
Windows are cut exactly as live: lost samples are filled as `live.js` does, then calibration starts on the first still second.

## Results in more detail

| File | What it holds |
|---|---|
| `leave_one_person_out.csv` | One row per participant, plus a row for the live sessions. Training always leaves out every session of the person tested. |
| `leave_one_live_session_out.csv` | Each full-routine live session, trained on the other live sessions only, or on those plus the study sessions. Both average 0.82. |
| `learning_curve.csv` | One other live session gives 0.63; six give 0.82. |
| `memory_tuning.csv` | No memory: 0.68 on participants, 0.82 live. The memory chosen on participants (hold 0, boost 4): 0.75 and 0.80. The demo memory (hold 0, boost 1): 0.72 and 0.83. Holding the label through pauses hurts on real data. |
| `split_comparison.csv` | Splitting by session versus by random activity piece. |

## Limits

- **One wearer, one brace.** The personalised scores come from a single person.
- **Brace fit matters.** The live session recorded with a different fit scores 0.66, with knee extension right only 35% of the time. Putting the brace on the same way as in the training sessions matters more than more data.
- **Sit-to-stand is the weakest exercise** for new people (14–52% right). For the presenter, it is right 71% of the time on average.
- **Exercises come in blocks**, as in the protocol. Rapid switching between exercises has not been tested.
- **No severity or bend angle.** Those still come from an upload.
