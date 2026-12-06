import re
import secrets
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from knee_demo.app import create_app
from knee_demo.auth import PASSWORDS
from knee_demo.repository import Repository
from knee_demo.settings import Settings
from tests.fixtures import build_test_release


def pytest_addoption(parser):
    parser.addoption("--real-csv-dir", default=None)
    parser.addoption("--raw-evidence", default=None)
    parser.addoption("--browser", action="store_true", default=False)


@pytest.fixture
def settings(tmp_path):
    return Settings(data_dir=tmp_path / "data", release_dir=tmp_path / "release",
                    signing_secret=secrets.token_urlsafe(32), origin="https://testserver",
                    allow_test_release=True)


@pytest.fixture
def release(settings):
    return build_test_release(settings.release_dir, settings)


def sign_in(client, username="patient_a", password="Correct-test-only-password!"):
    page = client.get("/auth/login")
    token = re.search(r'id="login-csrf" value="([^"]+)"', page.text).group(1)
    response = client.post("/auth/login", json={"username":username,"password":password},
                           headers={"Origin":"https://testserver","X-CSRF-Token":token})
    assert response.status_code == 200, response.text
    return response.json()


@pytest.fixture
def client(settings, release):
    repository = Repository(settings)
    password_hash = PASSWORDS.hash("Correct-test-only-password!")
    ids = {}
    for username, role in [("patient_a","patient"),("patient_b","patient"),("therapist","physiotherapist")]:
        ids[username] = repository.provision(username, password_hash, role, username)
    repository.assign(ids["therapist"], ids["patient_a"])
    with TestClient(create_app(settings), base_url="https://testserver", raise_server_exceptions=False) as browser:
        browser.ids = ids
        yield browser

