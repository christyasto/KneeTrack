"""End-to-end smoke test: sign in, upload a CSV, wait for the result, verify the download.

Runs the same journey a patient takes in the browser, over real HTTPS, and
prints how long each step took. Exit code 0 means every step passed.

Two ways to use it (run from deploy/knee-demo):

1. Against the built-in test server (test model, synthetic data; used by CI):
       python ops/smoke_test.py --start-fixture

2. Against a running deployment (for example local Compose):
       set SMOKE_PASSWORD=...   (PowerShell: $env:SMOKE_PASSWORD="...")
       python ops/smoke_test.py --base-url https://localhost:8443 --username demo_patient

Needs httpx (in requirements-test.txt). --start-fixture also needs the app's
test requirements and the openssl command (to make a temporary certificate).
"""
import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import httpx

APP_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = APP_ROOT / "knee_demo" / "web" / "synthetic-example.csv"
# Test-only password created by tests/fixture_server.py; never used for real accounts.
FIXTURE_PASSWORD = "Correct-test-only-password!"
TERMINAL = {"ready", "failed", "rejected", "expired"}


class SmokeFailure(Exception):
    pass


def step(name, results):
    """Context helper that times a step and records pass/fail."""
    class Timer:
        def __enter__(self):
            self.start = time.perf_counter()
            return self

        def __exit__(self, kind, error, trace):
            elapsed = (time.perf_counter() - self.start) * 1000
            results.append((name, error is None, elapsed))
            status = "PASS" if error is None else "FAIL"
            print(f"[{status}] {name} ({elapsed:.0f} ms)" + (f": {error}" if error else ""), flush=True)
            return False
    return Timer()


def expect(response, *codes):
    if response.status_code not in codes:
        raise SmokeFailure(f"HTTP {response.status_code}, expected {codes}: {response.text[:300]}")
    return response


def run_journey(base_url, origin, username, password, csv_path, timeout, insecure, require_model):
    data = Path(csv_path).read_bytes()
    results = []
    with httpx.Client(base_url=base_url, verify=not insecure, timeout=30, follow_redirects=False) as client:
        with step("service health", results):
            expect(client.get("/health/service"), 200)

        with step("sign in", results):
            page = expect(client.get("/auth/login"), 200)
            match = re.search(r'id="login-csrf" value="([^"]+)"', page.text)
            if not match:
                raise SmokeFailure("Login page has no CSRF token")
            identity = expect(client.post("/auth/login", json={"username": username, "password": password},
                                          headers={"Origin": origin, "X-CSRF-Token": match.group(1)}), 200).json()
            mutate = {"Origin": origin, "X-CSRF-Token": identity["csrf_token"]}

        with step("model ready", results):
            capabilities = expect(client.get("/v1/capabilities"), 200).json()
            if not capabilities["analysis_ready"]:
                if require_model:
                    raise SmokeFailure(f"analysis_ready is false: {capabilities['unavailable_reasons']}")
                print("       note: no approved model installed; skipping analysis steps")
            else:
                print(f"       model release: {capabilities['model_bundle_version']}")

        if capabilities["analysis_ready"]:
            with step("create session", results):
                body = {"recorded_at": None, "input_format": "raw_brace_csv_v1",
                        "file": {"name": "smoke-test.csv", "size_bytes": len(data),
                                 "sha256": hashlib.sha256(data).hexdigest()}}
                session = expect(client.post("/v1/sessions", json=body,
                                             headers={**mutate, "Idempotency-Key": str(uuid.uuid4())}), 201).json()

            with step("upload CSV", results):
                expect(client.put(session["source_upload_path"], content=data,
                                  headers={**mutate, "Content-Type": "application/octet-stream"}), 200, 202)

            with step("analysis finished", results):
                deadline = time.monotonic() + timeout
                while True:
                    current = expect(client.get("/v1/sessions/" + session["id"]), 200).json()
                    if current["status"] in TERMINAL:
                        break
                    if time.monotonic() > deadline:
                        raise SmokeFailure(f"still '{current['status']}' after {timeout} s")
                    time.sleep(0.5)
                if current["status"] != "ready":
                    raise SmokeFailure(f"status {current['status']}: {current.get('error')}")
                print(f"       outcome: {current['summary']['outcome']}")

            with step("segments listed", results):
                segments = expect(client.get(f"/v1/sessions/{session['id']}/segments"), 200).json()["items"]
                if not segments:
                    raise SmokeFailure("no segments returned")
                print(f"       segments: {len(segments)}")

            with step("result download verified", results):
                meta = expect(client.get("/v1/files/" + current["files"][0]["id"]), 200).json()
                content = expect(client.get(meta["download_path"]), 200).content
                if len(content) != meta["size_bytes"] or hashlib.sha256(content).hexdigest() != meta["sha256"]:
                    raise SmokeFailure("downloaded CSV does not match its recorded size/SHA-256")

        with step("sign out", results):
            expect(client.post("/auth/logout", headers=mutate), 204)
    return results


def make_certificate(folder):
    if not shutil.which("openssl"):
        raise SmokeFailure("openssl is needed to create a temporary certificate for --start-fixture")
    cert, key = folder / "cert.pem", folder / "key.pem"
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1",
                    "-subj", "/CN=localhost", "-keyout", str(key), "-out", str(cert)],
                   check=True, capture_output=True)
    return cert, key


def start_fixture(port, folder):
    cert, key = make_certificate(folder)
    log = open(folder / "fixture-server.log", "wb")
    process = subprocess.Popen([sys.executable, "-m", "tests.fixture_server", "--root", str(folder / "state"),
                                "--cert", str(cert), "--key", str(key), "--port", str(port)],
                               cwd=APP_ROOT, stdout=log, stderr=subprocess.STDOUT)
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise SmokeFailure(f"fixture server exited early; see {folder / 'fixture-server.log'}")
        try:
            if httpx.get(f"https://127.0.0.1:{port}/health/live", verify=False, timeout=2).status_code == 200:
                return process
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    process.terminate()
    raise SmokeFailure("fixture server did not become healthy within 60 s")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start-fixture", action="store_true",
                        help="start tests/fixture_server.py (test model) on --port and test it")
    parser.add_argument("--port", type=int, default=9443)
    parser.add_argument("--base-url", help="server to test, e.g. https://localhost:8443")
    parser.add_argument("--origin", help="the app's KNEE_ORIGIN (defaults to the base URL)")
    parser.add_argument("--username", default="patient_a")
    parser.add_argument("--csv", default=str(DEFAULT_CSV), help="recording to upload (synthetic by default)")
    parser.add_argument("--timeout", type=float, default=120, help="seconds to wait for the analysis")
    parser.add_argument("--insecure", action="store_true", help="skip TLS certificate checks (self-signed)")
    parser.add_argument("--allow-no-model", action="store_true",
                        help="pass even when no approved model is installed (sign-in/health only)")
    args = parser.parse_args()

    process, folder = None, None
    try:
        if args.start_fixture:
            folder = Path(tempfile.mkdtemp(prefix="knee-smoke-"))
            process = start_fixture(args.port, folder)
            base_url, origin = f"https://127.0.0.1:{args.port}", f"https://localhost:{args.port}"
            password, insecure = FIXTURE_PASSWORD, True
        else:
            if not args.base_url:
                parser.error("give --base-url, or use --start-fixture")
            base_url, origin = args.base_url.rstrip("/"), (args.origin or args.base_url).rstrip("/")
            password, insecure = os.environ.get("SMOKE_PASSWORD"), args.insecure
            if not password:
                parser.error("set the SMOKE_PASSWORD environment variable for --username")
        results = run_journey(base_url, origin, args.username, password, args.csv, args.timeout,
                              insecure, require_model=not args.allow_no_model)
    except (SmokeFailure, httpx.HTTPError, subprocess.CalledProcessError) as error:
        print(f"SMOKE TEST FAILED: {error}", flush=True)
        return 1
    finally:
        if process:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
        if folder:
            shutil.rmtree(folder, ignore_errors=True)
    total = sum(ms for _, _, ms in results)
    print(f"SMOKE TEST PASSED: {len(results)} steps in {total / 1000:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
