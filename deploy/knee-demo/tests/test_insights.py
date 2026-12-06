"""Patient insights: rule-based interpretation on top of stored predictions."""
from knee_demo import insights
from tests.conftest import sign_in
from tests.fixtures import raw_csv
from tests.test_api import create, put, settled


def segment(side, exercise, start, duration, bend=None, kind="repetition_candidate"):
    return {"side": side, "segment_kind": kind, "start_s": start, "end_s": start + duration,
            "exercise": {"status": "predicted" if exercise else "abstained", "label": exercise},
            "flexion": {"status": "predicted" if bend is not None else "abstained", "value_deg": bend}}


def session(left_pace, right_pace, left_bend, right_bend, reps=5):
    rows, t = [], 1.0
    for side, pace, bend in [("L", left_pace, left_bend), ("R", right_pace, right_bend)]:
        for _ in range(reps):
            rows.append(segment(side, "heel_slide", t, pace["heel"], bend)); t += 10
            rows.append(segment(side, "seated_knee_extension", t, pace["ext"], 80.0)); t += 10
            rows.append(segment(side, "sit_to_stand", t, 3.0, 75.0)); t += 10
    rows.append(segment("L", None, t, 2.0))
    rows.append(segment("R", "none_detected", t, 4.0, kind="background_window"))
    return rows


def medians(name):
    ref = insights.reference()
    return ({"heel": ref["rep_duration_s"][name]["heel_slide"]["median"],
             "ext": ref["rep_duration_s"][name]["seated_knee_extension"]["median"]},
            ref["heel_slide_peak_flexion_deg"][name]["median"])


def test_reference_is_logical():
    ref = insights.reference()
    for exercise in insights.SCORED_PACE:
        paces = [ref["rep_duration_s"][name][exercise]["median"] for name in ("healthy", "moderate", "severe")]
        assert paces == sorted(paces) and paces[0] < paces[-1]  # slower with severity
    bends = [ref["heel_slide_peak_flexion_deg"][name]["median"] for name in ("healthy", "moderate", "severe")]
    assert bends[0] >= bends[1] > bends[2]  # less bend with severity


def test_typical_healthy_session_is_in_healthy_range_but_not_perfect():
    pace, bend = medians("healthy")
    result = insights.session_insights(session(pace, pace, bend, bend))
    assert 90 <= result["score"] < 100 and result["status"] == "healthy_range" and result["focus_side"] is None
    assert result["feedback"][0]["tone"] == "good"
    heel = result["exercises"][0]
    assert heel["exercise"] == "heel_slide" and heel["reps"] == 10 and heel["sides"]["L"]["reps"] == 5
    assert len(result["timeline"]) == 32 and {"uncertain", "none_detected"} <= {t["kind"] for t in result["timeline"]}


def test_severe_one_sided_session_names_the_affected_knee():
    healthy, healthy_bend = medians("healthy")
    severe, severe_bend = medians("severe")
    result = insights.session_insights(session(severe, healthy, severe_bend, healthy_bend))
    assert result["focus_side"] == "L" and result["side_scores"]["R"] >= 90
    assert result["score"] == 40 and result["status"] == "needs_attention"
    texts = " ".join(item["text"] for item in result["feedback"])
    assert "Your left knee" in texts and "Your left leg took" in texts
    clinical = " ".join(item["text"] for item in insights.session_insights(
        session(severe, healthy, severe_bend, healthy_bend), "physiotherapist")["feedback"])
    assert "The left knee" in clinical and "The left leg took" in clinical and "Your" not in clinical


def test_scores_order_healthy_moderate_severe():
    scores = []
    for name in ("healthy", "moderate", "severe"):
        pace, bend = medians(name)
        healthy, healthy_bend = medians("healthy")
        scores.append(insights.session_insights(session(pace, healthy, bend, healthy_bend))["score"])
    assert scores[0] > scores[1] > scores[2]


def test_progress_tracks_one_knee_and_flags_improvement():
    healthy, healthy_bend = medians("healthy")
    severe, severe_bend = medians("severe")
    sessions = [({"id": "a", "recorded_at": "2026-11-01T09:00:00Z", "created_at": "x"},
                 session(severe, healthy, severe_bend, healthy_bend)),
                ({"id": "b", "recorded_at": "2026-11-08T09:00:00Z", "created_at": "y"},
                 session(healthy, healthy, healthy_bend, healthy_bend))]
    result = insights.progress(sessions)
    assert result["tracked_side"] == "L"
    assert result["points"][0]["score"] == 40 and result["points"][1]["status"] == "healthy_range"
    assert result["flags"] == ["Reached healthy range"]
    assert result["points"][0]["heel_slide"]["pace_s"] == severe["heel"]


def test_sit_to_stand_is_counted_per_brace():
    rows = [segment("L", "sit_to_stand", 10, 2.5), segment("R", "sit_to_stand", 10.3, 2.4),  # same rep, both braces
            segment("L", "sit_to_stand", 20, 2.5)]                                          # left brace only
    item = next(i for i in insights.session_insights(rows)["exercises"] if i["exercise"] == "sit_to_stand")
    assert item["two_legged"] and item["reps"] == 3 and item["plan_reps"] == 2 * insights.PLAN_REPS_PER_SIDE
    assert item["sides"]["L"]["reps"] == 2 and item["sides"]["R"]["reps"] == 1


def test_empty_session_has_no_score():
    result = insights.session_insights([segment("L", None, 1.0, 2.0)])
    assert result["score"] is None and result["status"] == "not_enough_data"


def test_too_few_repetitions_give_no_score():
    pace, _ = medians("healthy")
    rows = [segment("L", "seated_knee_extension", 10 * i, pace["ext"]) for i in range(insights.MIN_SCORED_REPS - 1)]
    result = insights.session_insights(rows)
    assert result["score"] is None and result["status"] == "not_enough_data" and result["side_scores"]["L"] is None
    assert "Not enough repetitions" in result["feedback"][0]["text"]


def test_wording_mentions_bend_only_when_estimated():
    pace, _ = medians("healthy")
    rows = [segment("L", "seated_knee_extension", 10 * i, pace["ext"], 60.0) for i in range(insights.MIN_SCORED_REPS)]
    for audience in ("patient", "physiotherapist"):
        result = insights.session_insights(rows, audience)
        assert result["status"] == "healthy_range"
        first = result["feedback"][0]["text"]
        assert "pace" in first.lower() and "bend" not in first


def test_slow_knee_without_bend_estimate_is_not_said_to_bend_less():
    severe, _ = medians("severe")
    rows = [segment("L", "heel_slide", 10 * i, severe["heel"]) for i in range(insights.MIN_SCORED_REPS)]
    result = insights.session_insights(rows)
    assert result["status"] == "needs_attention"
    first = result["feedback"][0]["text"]
    assert "moving more slowly than typical" in first and "bend" not in first
    clinical = insights.session_insights(rows, "physiotherapist")["feedback"][0]["text"]
    assert "(slow pace)" in clinical and "bend" not in clinical


def test_severe_knee_with_bend_estimate_names_both():
    healthy, healthy_bend = medians("healthy")
    severe, severe_bend = medians("severe")
    first = insights.session_insights(session(severe, healthy, severe_bend, healthy_bend))["feedback"][0]["text"]
    assert first.startswith("Your left knee is moving more slowly and bending less than typical")


def test_insight_and_progress_routes_respect_access(client):
    actor = sign_in(client)
    created = create(client, actor).json()
    assert client.get(f"/v1/sessions/{created['id']}/insights").status_code == 409
    assert put(client, actor, created, raw_csv()).status_code == 202
    assert settled(client, created["id"])["status"] == "ready"
    body = client.get(f"/v1/sessions/{created['id']}/insights").json()
    assert {"score", "status", "exercises", "feedback", "timeline"} <= set(body)
    progress = client.get(f"/v1/patients/{actor['user_id']}/progress").json()
    assert len(progress["points"]) == 1 and progress["points"][0]["session_id"] == created["id"]
    assert client.get("/patients/" + actor["user_id"]).status_code == 200
    sign_in(client, "patient_b")
    assert client.get(f"/v1/sessions/{created['id']}/insights").status_code == 404
    assert client.get(f"/v1/patients/{actor['user_id']}/progress").status_code in (403, 404)
    sign_in(client, "therapist")
    assert client.get(f"/v1/patients/{actor['user_id']}/progress").status_code == 200
    assert client.get("/monitoring").status_code == 200


def test_perfect_score_needs_every_rep_in_best_healthy_quarter():
    ref = insights.reference()["rep_duration_s"]["healthy"]
    best = {"heel": ref["heel_slide"]["p25"], "ext": ref["seated_knee_extension"]["p25"]}
    best_bend = insights.reference()["heel_slide_peak_flexion_deg"]["healthy"]["p75"]
    assert insights.session_insights(session(best, best, best_bend, best_bend))["score"] == 100
    rows = session(best, best, best_bend, best_bend)
    slow = next(r for r in rows if r["side"] == "L" and r["exercise"]["label"] == "heel_slide")
    slow["end_s"] = slow["start_s"] + insights.reference()["rep_duration_s"]["severe"]["heel_slide"]["median"]
    assert insights.session_insights(rows)["side_scores"]["L"] < 100  # one slow rep is enough to lose 100


def test_status_bands_and_improving_flag():
    assert [insights._status(s) for s in (95, 85, 65, 40, None)] == [
        "healthy_range", "on_track", "progressing", "needs_attention", "not_enough_data"]
    point = lambda score: {"score": score, "status": insights._status(score)}
    assert insights.flags([point(60), point(85)]) == ["Improving"]
    assert insights.flags([point(60), point(92)]) == ["Reached healthy range"]
    assert insights.flags([point(92), point(80)]) == ["Score dropped"]
