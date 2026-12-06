"""Monitoring tab: published drift reports (GET /v1/drift and /monitoring/drift/NAME)."""
import json
import secrets

import pytest

from knee_demo import drift_reports
from knee_demo.settings import Settings
from tests.conftest import sign_in


def report(verdict, generated_at, title, **extra):
    return {"verdict": verdict, "generated_at": generated_at, "title": title, "summary": f"{verdict} summary",
            "model_bundle_version": "test-release", "drift_detected": verdict == "Drift Detected",
            "reference": {"recordings": 15, "segments": 1200}, "current": {"recordings": 15, "segments": 1210},
            "checks": [{"key": "features", "name": "Signal measurements", "level": verdict if verdict != "Not enough data" else "Stable",
                        "headline": "0 of 22 measurements changed", "action": "No action needed."}], **extra}


@pytest.fixture
def settings(tmp_path):
    folder = tmp_path / "drift"
    folder.mkdir()
    published = {"A": report("Stable", "2026-12-01T10:00:05Z", "A. Same population"),
                 "B": report("Drift Detected", "2026-12-01T10:00:40Z", "B. Sensor wear", note="SIMULATED data", demo=True),
                 "week48": report("Changing", "2026-11-24T09:00:00Z", "Week 48 uploads", series="Weekly", period="Week 48")}
    for name, data in published.items():
        (folder / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")
        (folder / f"{name}.html").write_text(f"<!doctype html><title>{name}</title><p>report {name}</p>", encoding="utf-8")
    (folder / "bad name.json").write_text(json.dumps(report("Stable", "2026-12-02T00:00:00Z", "skipped")), encoding="utf-8")
    (folder / "broken.json").write_text("{not json", encoding="utf-8")
    (folder / "other.json").write_text(json.dumps({"verdict": "MAYBE"}), encoding="utf-8")
    (tmp_path / "secret.html").write_text("outside the drift folder", encoding="utf-8")
    return Settings(data_dir=tmp_path / "data", release_dir=tmp_path / "release", drift_dir=folder,
                    signing_secret=secrets.token_urlsafe(32), origin="https://testserver", allow_test_release=True)


def test_drift_list_is_physiotherapist_only(client):
    assert client.get("/v1/drift").status_code == 401
    sign_in(client, "patient_a")
    response = client.get("/v1/drift")
    assert response.status_code == 403 and response.json()["error"]["code"] == "ACTION_NOT_ALLOWED"


def test_drift_list_shows_valid_reports_newest_day_first(client):
    sign_in(client, "therapist")
    assert client.get("/v1/drift?all=1").status_code == 422
    body = client.get("/v1/drift").json()
    assert body["available"] is True
    assert [r["name"] for r in body["reports"]] == ["A", "B", "week48"]  # same day by name, then older days
    first = body["reports"][1]
    assert first["verdict"] == "Drift Detected" and first["note"] == "SIMULATED data" and first["has_report"] is True
    assert first["demo"] is True and body["reports"][0]["demo"] is False
    assert first["current"] == {"recordings": 15, "segments": 1210, "skipped_in_reference": 0}
    weekly = body["reports"][2]
    assert (weekly["series"], weekly["period"]) == ("Weekly", "Week 48") and first["series"] is None
    assert first["checks"][0] == {"key": "features", "name": "Signal measurements", "level": "Drift Detected",
                                  "headline": "0 of 22 measurements changed", "action": "No action needed."}


def test_drift_report_page_is_static_and_contained(client):
    assert client.get("/monitoring/drift/A", follow_redirects=False).status_code == 303
    sign_in(client, "patient_a")
    assert client.get("/monitoring/drift/A").status_code == 403
    sign_in(client, "therapist")
    response = client.get("/monitoring/drift/B")
    assert response.status_code == 200 and "report B" in response.text
    policy = response.headers["content-security-policy"]
    assert "default-src 'none'" in policy and "style-src 'unsafe-inline'" in policy and "script-src" not in policy
    for name in ["missing", "..%2Fsecret", "bad%20name", "broken"]:
        assert client.get("/monitoring/drift/" + name).status_code == 404
    # The relaxed style policy applies to report pages only.
    assert "unsafe-inline" not in client.get("/monitoring").headers["content-security-policy"]


def test_drift_scenarios_page_needs_sign_in(client):
    assert client.get("/drift-scenarios", follow_redirects=False).status_code == 303
    sign_in(client, "therapist")
    page = client.get("/drift-scenarios")
    assert page.status_code == 200 and 'id="drift-view"' in page.text and "unsafe-inline" not in page.headers["content-security-policy"]


def test_no_drift_folder_means_no_reports(tmp_path):
    assert drift_reports.list_reports(None) == [] and drift_reports.list_reports(tmp_path / "absent") == []
    assert drift_reports.report_html(None, "A") is None


def test_report_names_cannot_escape_the_folder(tmp_path):
    folder = tmp_path / "drift"
    folder.mkdir()
    (tmp_path / "secret.html").write_text("no", encoding="utf-8")
    for name in ["../secret", "..", ".hidden", "a/b", "x" * 65]:
        assert drift_reports.report_html(folder, name) is None


def test_summary_carries_scenario_group_and_creep_direction(tmp_path):
    path = tmp_path / "E.json"
    path.write_text(json.dumps(report("Changing", "2026-12-03T10:00:00Z", "E. Sicker patients", demo=True, group="model",
                                      sensors={"creep_change_pct_per_min": -1.25})), encoding="utf-8")
    summary = drift_reports.summarise(path)
    assert summary["group"] == "model" and summary["sensor_creep_change"] == -1.25
    path.write_text(json.dumps(report("Stable", "2026-12-03T10:00:00Z", "A", sensors="broken")), encoding="utf-8")
    summary = drift_reports.summarise(path)
    assert summary["group"] is None and summary["sensor_creep_change"] is None
