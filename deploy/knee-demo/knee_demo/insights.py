"""Plain-language insights on top of stored predictions.

Rule-based and deterministic: nothing here changes a prediction. Each session's segments are compared with
reference ranges that the approved release measured on the validation donor group (insight_reference.json):
- pace (seconds per repetition) for heel slide and seated knee extension: slower movement goes with a stiffer knee;
- heel-slide peak bend, the only bend estimate that tracks severity in the simulated cohort;
- left versus right balance.
Sit-to-stand pace and the other bend estimates do not separate healthy from severe, so they are shown but not scored.
A knee gets a score only with at least MIN_SCORED_REPS recognised heel slides or seated knee extensions, and the
messages mention bend only when a heel-slide bend was actually estimated.

Score: every scored repetition (its pace, and its bend for heel slides) is placed between the best quarter of the
healthy validation group (0) and the severe median (1); the knee's score is 100 - 60 x the mean over repetitions.
So 100 needs every repetition to be as good as the best quarter of healthy knees; a typical healthy session scores
about 90 (77-96 on the simulated test set), moderate 60-88, severe 31-64.
Bands: 90+ in the healthy range, 80+ on track, 60+ making progress, below 60 needs attention.
"""
import json
import statistics
from functools import lru_cache
from pathlib import Path

EXERCISES = ("heel_slide", "seated_knee_extension", "sit_to_stand")
NAMES = {"heel_slide": "heel slide", "seated_knee_extension": "seated knee extension", "sit_to_stand": "sit to stand"}
SCORED_PACE = ("heel_slide", "seated_knee_extension")
BOTH_LEGS = ("sit_to_stand",)  # both legs move together; still counted per leg, one brace each (5 per leg)
PLAN_REPS_PER_SIDE = 5
MIN_SCORED_REPS = 3  # per knee; every simulated test recording has at least 2, a full session 5 or more
SIDES = {"L": "left", "R": "right"}


@lru_cache(maxsize=1)
def reference():
    return json.loads(Path(__file__).with_name("insight_reference.json").read_text(encoding="utf-8"))


def _median(values):
    return round(statistics.median(values), 2) if values else None


def _position(value, healthy, severe):
    """0 at the healthy anchor (best quarter of healthy knees), 1 at the severe median, clipped to [0, 1.25]."""
    if value is None or severe == healthy:
        return None
    return min(1.25, max(0.0, (value - healthy) / (severe - healthy)))


def _band(value, ranges, higher_is_worse=True):
    """Which validation group the value sits closest to: healthy / moderate / severe."""
    if value is None:
        return None
    medians = {name: ranges[name]["median"] for name in ("healthy", "moderate", "severe")}
    return min(medians, key=lambda name: abs(medians[name] - value))


def _status(score):
    if score is None:
        return "not_enough_data"
    return ("healthy_range" if score >= 90 else "on_track" if score >= 80 else "progressing" if score >= 60
            else "needs_attention")


def session_insights(segments, audience="patient"):
    """segments: stored prediction payloads of one ready session; audience: patient or physiotherapist."""
    ref = reference()
    reps = {(side, ex): [] for side in SIDES for ex in EXERCISES}
    timeline = []
    for row in segments:
        label = row["exercise"].get("label") if row["exercise"].get("status") == "predicted" else None
        kind = "uncertain" if row["exercise"].get("status") != "predicted" else label
        timeline.append({"side": row["side"], "start_s": round(row["start_s"], 2), "end_s": round(row["end_s"], 2),
                         "kind": kind})
        if row["segment_kind"] == "repetition_candidate" and label in EXERCISES:
            flexion = row["flexion"]["value_deg"] if row["flexion"].get("status") == "predicted" else None
            reps[(row["side"], label)].append({"duration_s": row["end_s"] - row["start_s"], "flexion_deg": flexion,
                                               "start_s": round(row["start_s"], 2)})
    exercises, positions = [], {side: [] for side in SIDES}
    bend_ref = ref["heel_slide_peak_flexion_deg"]
    for ex in EXERCISES:
        both = reps[("L", ex)] + reps[("R", ex)]
        pace_ref = {name: ref["rep_duration_s"][name][ex] for name in ("healthy", "moderate", "severe")}
        sides = {}
        for side in SIDES:
            items = reps[(side, ex)]
            bends = [r["flexion_deg"] for r in items if r["flexion_deg"] is not None]
            pace = _median([r["duration_s"] for r in items])
            bend = _median(bends) if ex == "heel_slide" else None
            sides[side] = {"reps": len(items), "pace_s": pace, "peak_bend_deg": bend,
                           "pace_band": _band(pace, pace_ref) if ex in SCORED_PACE else None,
                           "bend_band": _band(-bend, {k: {"median": -v["median"]} for k, v in bend_ref.items()})
                           if bend is not None else None,
                           "reps_detail": [{"start_s": r["start_s"], "pace_s": round(r["duration_s"], 2),
                                            "bend_deg": round(r["flexion_deg"], 1) if ex == "heel_slide" and
                                            r["flexion_deg"] is not None else None} for r in items]}
            if ex in SCORED_PACE:  # per repetition, so uneven or occasional slow reps lower the score
                for r in items:
                    positions[side].append(_position(r["duration_s"], pace_ref["healthy"]["p25"],
                                                     pace_ref["severe"]["median"]))
                    if ex == "heel_slide" and r["flexion_deg"] is not None:
                        positions[side].append(_position(r["flexion_deg"], bend_ref["healthy"]["p75"],
                                                         bend_ref["severe"]["median"]))
        exercises.append({"exercise": ex, "two_legged": ex in BOTH_LEGS, "reps": len(both),
                          "plan_reps": 2 * PLAN_REPS_PER_SIDE,
                          "pace_s": _median([r["duration_s"] for r in both]), "pace_scored": ex in SCORED_PACE,
                          "pace_reference_s": pace_ref, "sides": sides,
                          "bend_reference_deg": bend_ref if ex == "heel_slide" else None})
    scored_reps = {side: sum(len(reps[(side, ex)]) for ex in SCORED_PACE) for side in SIDES}
    side_scores = {side: round(100 - 60 * statistics.mean(values))
                   if values and scored_reps[side] >= MIN_SCORED_REPS else None
                   for side, values in positions.items()}
    scored = {side: value for side, value in side_scores.items() if value is not None}
    focus = min(scored, key=scored.get) if scored else None
    score = scored[focus] if focus else None
    if focus and len(scored) == 2 and abs(scored["L"] - scored["R"]) < 8:
        focus = None
    return {"score": score, "status": _status(score), "side_scores": side_scores, "focus_side": focus,
            "exercises": exercises, "feedback": feedback(exercises, score, focus, audience, list(scored)),
            "timeline": timeline,
            "reference": {"source": ref["source"], "model_bundle_version": ref["model_bundle_version"]}}


def _findings(exercises, knees):
    """What the scored measurements show for these knees: (slower pace, bend estimated, reduced bend)."""
    slow = any(item["sides"][side]["pace_band"] in ("moderate", "severe")
               for item in exercises if item["pace_scored"] for side in knees)
    bends = [item["sides"][side]["bend_band"] for item in exercises if item["exercise"] == "heel_slide"
             for side in knees if item["sides"][side]["bend_band"]]
    return slow, bool(bends), any(band in ("moderate", "severe") for band in bends)


def feedback(exercises, score, focus=None, audience="patient", scored_sides=SIDES):
    """Short messages: overall first, then what stands out. Patients get encouraging second-person wording;
    physiotherapists get the same findings in neutral clinical wording. The overall message names only what was
    measured: bend only when a heel-slide bend was estimated, slower or less only when that measurement shows it."""
    patient = audience == "patient"
    your = "your" if patient else "the"
    cap = lambda text: text[0].upper() + text[1:]
    notes = []
    status = _status(score)
    knee = f"{your} {SIDES[focus]} knee" if focus else f"{your} knees" if patient else "both knees"
    one = focus is not None
    verb = lambda singular, plural: singular if one else plural
    slow, bend_measured, less_bend = _findings(exercises, [focus] if focus else list(scored_sides))
    if status == "not_enough_data":
        notes.append(("info", f"Not enough repetitions were recognised for a score: it needs at least {MIN_SCORED_REPS} "
                              "heel slides or seated knee extensions per knee." if patient
                      else f"No score: fewer than {MIN_SCORED_REPS} recognised heel slides or seated knee extensions "
                           "per knee."))
    elif status == "healthy_range":
        notes.append(("good", f"Great session. The {'pace and bend' if bend_measured else 'pace'} of {knee} "
                              f"{'are' if bend_measured else 'is'} in the range we see for healthy knees." if patient
                      else f"{'Pace and heel-slide bend' if bend_measured else 'Pace'} of {knee} "
                           f"{'are' if bend_measured else 'is'} within the healthy reference range."))
    elif status == "on_track":
        notes.append(("good", f"Good session. {cap(knee)} {verb('is', 'are')} close to the range we see for healthy "
                              "knees. Keep going with your plan." if patient
                      else f"{cap(knee)} {verb('is', 'are')} close to the healthy reference range."))
    elif status == "progressing":
        parts = ([verb("moves", "move") + " a little slower"] if slow else []) + \
                ([verb("bends", "bend") + " a little less"] if less_bend else [])
        clinical = (["slower"] if slow else []) + (["bending less"] if less_bend else [])
        notes.append(("info", f"Good work. {cap(knee)} " + (" and ".join(parts) + " than a fully healthy knee" if parts
                      else verb("is", "are") + " not yet at the level of a fully healthy knee") +
                      ". Keep going with your plan." if patient
                      else f"{cap(knee)} {verb('is', 'are')} " + (" and ".join(clinical) + " than the healthy reference"
                           if clinical else "between the healthy and moderate references") + "."))
    elif status == "needs_attention":
        parts = (["moving more slowly"] if slow else []) + (["bending less"] if less_bend else [])
        clinical = (["slow pace"] if slow else []) + (["reduced heel-slide bend"] if less_bend else [])
        notes.append(("attention", f"{cap(knee)} {verb('is', 'are')} " + (" and ".join(parts) + " than typical" if parts
                                   else "well below the healthy range") +
                                   ". That is normal early in recovery; go at your own pace." if patient
                      else f"{cap(knee)} {verb('is', 'are')} well below the healthy reference" +
                           (" (" + " and ".join(clinical) + ")." if clinical else ".")))
    for item in exercises:
        name = NAMES[item["exercise"]]
        if item["reps"] == 0:
            notes.append(("info", f"No {name} repetitions were detected in this recording."))
            continue
        left, right = item["sides"]["L"]["pace_s"], item["sides"]["R"]["pace_s"]
        if item["pace_scored"] and left and right:
            slow, fast = (("left", "right") if left > right else ("right", "left"))
            ratio = max(left, right) / min(left, right)
            if ratio >= 1.25:
                notes.append(("attention", f"{cap(your)} {slow} leg took {round((ratio - 1) * 100)}% longer per {name} "
                                           f"than {your} {fast} leg."))
        if item["exercise"] == "heel_slide":
            for side in SIDES:
                values = item["sides"][side]
                if values["bend_band"] == "healthy" and (focus is None or side == focus):
                    notes.append(("good", f"{cap(your)} {SIDES[side]} heel slides reach a typical healthy bend "
                                          f"(about {round(values['peak_bend_deg'])}°)."))
    if any(item["exercise"] == "sit_to_stand" and item["reps"] < item["plan_reps"] for item in exercises):
        notes.append(("info", "Sit-to-stand repetitions are often under-counted by the brace; your physiotherapist sees the full recording."
                      if patient else "Sit-to-stand counts are often too low (a known model limitation); check the timeline."))
    if patient:
        notes.append(("info", "If an exercise hurts, stop and mention it to your physiotherapist."))
    return [{"tone": tone, "text": text} for tone, text in notes]


def progress(sessions):
    """sessions: [(session dict, segments)] oldest first -> trend points for the knee that needs most work overall."""
    insights = [(session, session_insights(segments)) for session, segments in sessions]
    totals = {side: [i["side_scores"][side] for _, i in insights if i["side_scores"][side] is not None] for side in SIDES}
    means = {side: statistics.mean(values) for side, values in totals.items() if values}
    side = min(means, key=means.get) if means else "R"
    points = []
    for session, insight in insights:
        point = {"session_id": session["id"], "recorded_at": session.get("recorded_at"), "created_at": session["created_at"],
                 "score": insight["side_scores"][side], "status": _status(insight["side_scores"][side]),
                 "side_scores": insight["side_scores"]}
        for item in insight["exercises"]:
            values = item["sides"][side]
            point[item["exercise"]] = {"reps": item["reps"], "pace_s": values["pace_s"],
                                       "peak_bend_deg": values["peak_bend_deg"]}
        points.append(point)
    return {"tracked_side": side, "points": points, "flags": flags(points),
            "reference": {name: {"heel_slide_pace_s": reference()["rep_duration_s"][name]["heel_slide"]["median"],
                                 "seated_knee_extension_pace_s":
                                     reference()["rep_duration_s"][name]["seated_knee_extension"]["median"],
                                 "heel_slide_bend_deg": reference()["heel_slide_peak_flexion_deg"][name]["median"]}
                          for name in ("healthy", "moderate", "severe")}}


def flags(points):
    """Therapist flags. "Score dropped": latest is 8+ points below the session before.
    "Improving": latest is 8+ points above the lowest of the previous three sessions (recent recovery);
    "Reached healthy range" instead when that improvement takes the latest session into the healthy range."""
    if not points:
        return []
    latest, out = points[-1], []
    if latest["status"] == "needs_attention":
        out.append("Needs attention")
    if latest["score"] is None:
        return out
    before = points[-2]["score"] if len(points) >= 2 else None
    recent = [p["score"] for p in points[-4:-1] if p["score"] is not None]
    if before is not None and latest["score"] - before <= -8:
        out.append("Score dropped")
    elif recent and latest["score"] - min(recent) >= 8:
        out.append("Reached healthy range" if latest["status"] == "healthy_range" else "Improving")
    return out
