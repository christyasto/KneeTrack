"""Locust load test sized to how the app is designed to work.

The app deliberately runs ONE analysis job at a time, keeps at most 9 uploads or
jobs waiting, and allows 3 open sessions per patient (knee_demo/settings.py).
So the test has two kinds of users:

  Browsing users  - signed-in patients and physiotherapists reading history,
                    session details and results. Measures everyday speed.
  Uploading users - patients uploading the synthetic CSV and waiting for the
                    result. Measures the analysis queue. "Busy" answers
                    (503 SERVICE_BUSY, 429 OPEN_SESSION_LIMIT) are the app's
                    designed back-pressure, so they are counted separately,
                    not as failures. Any 500 is a failure.

Each simulated user signs in once (sign-in is deliberately slow: Argon2).

Run against the built-in test server (test model, synthetic data):
    python -m tests.fixture_server --root <empty dir> --cert cert.pem --key key.pem --port 9443
    locust -f ops/locustfile.py --host https://127.0.0.1:9443 \
        --headless -u 20 -r 2 -t 5m --csv loadtest-results/read
See ops/README.md for the scenarios and pass criteria.

Settings (environment variables):
    LOADTEST_ORIGIN    the app's KNEE_ORIGIN (default https://localhost:<port of --host>)
    LOADTEST_PATIENTS  comma-separated patient usernames (default patient_a,patient_b)
    LOADTEST_PHYSIOS   comma-separated physiotherapist usernames (default therapist)
    LOADTEST_PASSWORD  shared password (default: the fixture server's test-only password)
    LOADTEST_CSV       file to upload (default: the bundled synthetic CSV)
"""
import hashlib
import itertools
import os
import re
import time
import uuid
from pathlib import Path
from urllib.parse import urlsplit

import urllib3
from locust import HttpUser, between, events, task

# Local/test deployments use self-signed or mkcert certificates.
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

APP_ROOT = Path(__file__).resolve().parents[1]
CSV_BYTES = Path(os.environ.get("LOADTEST_CSV", APP_ROOT / "knee_demo" / "web" / "synthetic-example.csv")).read_bytes()
PASSWORD = os.environ.get("LOADTEST_PASSWORD", "Correct-test-only-password!")
PATIENTS = itertools.cycle(os.environ.get("LOADTEST_PATIENTS", "patient_a,patient_b").split(","))
PHYSIOS = itertools.cycle(os.environ.get("LOADTEST_PHYSIOS", "therapist").split(","))
BACKPRESSURE = {"SERVICE_BUSY", "OPEN_SESSION_LIMIT"}


class AppUser(HttpUser):
    abstract = True

    def on_start(self):
        self.client.verify = False
        host = urlsplit(self.host)
        self.origin = os.environ.get("LOADTEST_ORIGIN", f"https://localhost:{host.port or 443}")
        self.sign_in(next(self.accounts))

    def sign_in(self, username):
        page = self.client.get("/auth/login", name="GET /auth/login")
        token = re.search(r'id="login-csrf" value="([^"]+)"', page.text).group(1)
        response = self.client.post("/auth/login", json={"username": username, "password": PASSWORD},
                                    headers={"Origin": self.origin, "X-CSRF-Token": token}, name="POST /auth/login")
        response.raise_for_status()
        self.identity = response.json()
        self.mutate = {"Origin": self.origin, "X-CSRF-Token": self.identity["csrf_token"]}


class BrowsingPatient(AppUser):
    """Patient looking at their history and results."""
    weight = 3
    wait_time = between(1, 3)
    accounts = PATIENTS

    def on_start(self):
        super().on_start()
        self.ready_ids = []

    @task(3)
    def history(self):
        items = self.client.get("/v1/sessions?limit=20", name="GET /v1/sessions").json().get("items", [])
        self.ready_ids = [item["id"] for item in items if item["status"] == "ready"]

    @task(2)
    def session_detail(self):
        if self.ready_ids:
            identifier = self.ready_ids[0]
            self.client.get("/v1/sessions/" + identifier, name="GET /v1/sessions/{id}")
            self.client.get(f"/v1/sessions/{identifier}/segments", name="GET /v1/sessions/{id}/segments")

    @task(1)
    def status(self):
        self.client.get("/v1/me", name="GET /v1/me")
        self.client.get("/v1/capabilities", name="GET /v1/capabilities")


class BrowsingPhysio(AppUser):
    """Physiotherapist reviewing assigned patients."""
    weight = 1
    wait_time = between(1, 3)
    accounts = PHYSIOS

    @task
    def review(self):
        patients = self.client.get("/v1/patients", name="GET /v1/patients").json().get("items", [])
        for patient in patients[:3]:
            self.client.get("/v1/sessions?patient_id=" + patient["patient_id"], name="GET /v1/sessions?patient_id")


class UploadingPatient(AppUser):
    """Patient uploading a recording and waiting for the analysis."""
    weight = 1
    wait_time = between(5, 10)
    accounts = PATIENTS

    @task
    def upload_and_wait(self):
        body = {"recorded_at": None, "input_format": "raw_brace_csv_v1",
                "file": {"name": "loadtest.csv", "size_bytes": len(CSV_BYTES),
                         "sha256": hashlib.sha256(CSV_BYTES).hexdigest()}}
        with self.client.post("/v1/sessions", json=body, name="POST /v1/sessions", catch_response=True,
                              headers={**self.mutate, "Idempotency-Key": str(uuid.uuid4())}) as response:
            if response.status_code in (429, 503) and response.json()["error"]["code"] in BACKPRESSURE:
                response.success()  # designed back-pressure, reported via the event below
                events.request.fire(request_type="BUSY", name=response.json()["error"]["code"],
                                    response_time=response.elapsed.total_seconds() * 1000,
                                    response_length=0, exception=None, context={})
                return
            if response.status_code != 201:
                response.failure(f"create {response.status_code}")
                return
            session = response.json()
        upload = self.client.put(session["source_upload_path"], data=CSV_BYTES, name="PUT /v1/sessions/{id}/source",
                                 headers={**self.mutate, "Content-Type": "application/octet-stream"})
        if upload.status_code not in (200, 202):
            return
        started, status = time.monotonic(), None
        while time.monotonic() - started < 700:  # 600 s queue limit + 60 s job limit + margin
            status = self.client.get("/v1/sessions/" + session["id"], name="GET /v1/sessions/{id} (poll)").json()["status"]
            if status in ("ready", "failed", "rejected", "expired"):
                break
            time.sleep(1)
        # One synthetic "request" per analysis so job time appears in the Locust report.
        events.request.fire(request_type="JOB", name=f"analysis {status}",
                            response_time=(time.monotonic() - started) * 1000, response_length=0,
                            exception=None if status == "ready" else Exception(f"analysis ended {status}"),
                            context={})
