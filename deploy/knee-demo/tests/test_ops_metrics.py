import json
import logging

from tests.conftest import sign_in
from tests.fixtures import raw_csv
from tests.test_api import create, put, settled


def test_metrics_are_physiotherapist_only(client):
    assert client.get("/v1/metrics").status_code == 401
    sign_in(client, "patient_a")
    response = client.get("/v1/metrics")
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "ACTION_NOT_ALLOWED"


def test_metrics_report_requests_jobs_and_model(client):
    patient = sign_in(client, "patient_a")
    session = create(client, patient).json()
    assert put(client, patient, session, raw_csv()).status_code == 202
    assert settled(client, session["id"])["status"] == "ready"
    client.get("/v1/sessions/" + session["id"])
    client.get("/no-such-page")

    sign_in(client, "therapist")
    assert client.get("/v1/metrics?verbose=1").status_code == 422
    body = client.get("/v1/metrics").json()

    requests = body["requests"]
    assert requests["total"] >= 6 and requests["by_status_class"]["4xx"] >= 1
    assert requests["latency_ms"]["p50"] is not None and requests["latency_ms"]["p95"] >= requests["latency_ms"]["p50"]
    routes = {(row["method"], row["route"], row["status"]) for row in requests["by_route"]}
    assert ("GET", "/v1/sessions/{identifier}", 200) in routes
    assert ("POST", "/v1/sessions", 201) in routes
    assert ("GET", "unmatched", 404) in routes
    # Concrete identifiers never appear, only templates.
    assert session["id"] not in json.dumps(body)

    jobs = body["jobs"]
    assert jobs["sessions_by_status"]["ready"] == 1 and jobs["finished"] == 1 and jobs["failure_rate"] == 0.0
    assert jobs["queue_depth"] == 0 and jobs["queue_wait_seconds"]["p50"] is not None
    assert body["model"]["analysis_ready"] is True and body["model"]["model_bundle_version"]

    behaviour = body["behaviour"]
    assert behaviour["sessions"] == 1 and behaviour["segments"] > 0
    assert 0.0 <= behaviour["uncertain_rate"] <= 1.0
    answered = round(behaviour["segments"] * (1 - behaviour["uncertain_rate"]))
    assert sum(behaviour["exercise_mix"].values()) == answered
    assert set(behaviour["exercise_mix"]) <= {"heel_slide", "seated_knee_extension", "sit_to_stand", "none_detected"}


def test_model_behaviour_is_empty_before_any_analysis(client):
    sign_in(client, "therapist")
    behaviour = client.get("/v1/metrics").json()["behaviour"]
    assert behaviour["sessions"] == 0 and behaviour["segments"] == 0 and behaviour["uncertain_rate"] is None


def test_reference_uncertain_rate_reads_release_evidence(tmp_path):
    from knee_demo.metrics import reference_uncertain_rate
    assert reference_uncertain_rate(tmp_path) is None
    (tmp_path / "evidence").mkdir()
    (tmp_path / "evidence" / "evaluation.json").write_text(json.dumps({"test_held_out_donor_P08": {"coverage": 0.9}}))
    assert reference_uncertain_rate(tmp_path) == 0.1


def test_request_log_has_route_template_and_status(client, caplog):
    patient = sign_in(client, "patient_a")
    session = create(client, patient).json()
    with caplog.at_level(logging.INFO, logger="knee.http"):
        client.get("/v1/sessions/" + session["id"])
    records = [json.loads(r.getMessage()) for r in caplog.records if r.name == "knee.http"]
    entry = [r for r in records if r.get("event") == "request"][-1]
    assert entry["route"] == "/v1/sessions/{identifier}" and entry["status"] == 200 and entry["method"] == "GET"
    assert session["id"] not in json.dumps(records)


def test_docs_page_loads_pinned_swagger_without_inline_script(client):
    response = client.get("/docs")
    assert response.status_code == 200
    policy = response.headers["content-security-policy"]
    assert "https://cdn.jsdelivr.net/npm/swagger-ui-dist@5.17.14/" in policy and "unsafe-inline" not in policy
    page = response.text
    assert page.count('integrity="sha384-') == 2
    assert '<script src="/static/swagger-init.js"></script>' in page
    assert "<script>" not in page
    assert client.get("/static/swagger-init.js").status_code == 200
    assert client.get("/openapi.json").json()["paths"]["/v1/metrics"]["get"]["security"] == [{"SessionCookie": []}]
    # The relaxed policy applies to /docs only.
    assert "cdn.jsdelivr.net" not in client.get("/auth/login").headers["content-security-policy"]
