"""Browser automation over synthetic data, not physical-device qualification."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

PROJECT=Path(__file__).resolve().parents[1]
ORIGIN="https://localhost:9443"


@pytest.fixture(scope="module")
def browser_runtime(request,tmp_path_factory):
    if not request.config.getoption("--browser"):
        pytest.skip("Use --browser for the separate browser harness")
    from playwright.sync_api import sync_playwright
    root=tmp_path_factory.mktemp("knee_browser")
    openssl=os.environ.get("KNEE_OPENSSL") or shutil.which("openssl")
    if not openssl:
        fallback=Path("C:/Program Files/Git/usr/bin/openssl.exe")
        if fallback.exists():openssl=str(fallback)
    if not openssl:pytest.fail("OpenSSL is required to generate temporary fixture TLS")
    certificate,key=root/"server.crt",root/"server.key"
    subprocess.run([openssl,"req","-x509","-newkey","rsa:2048","-nodes","-days","2","-subj","/CN=localhost",
                    "-addext","subjectAltName=DNS:localhost,IP:127.0.0.1","-keyout",str(key),"-out",str(certificate)],
                   check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    server=subprocess.Popen([sys.executable,"-m","tests.fixture_server","--root",str(root),"--cert",str(certificate),"--key",str(key)],
                             cwd=PROJECT,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    try:
        for _ in range(100):
            try:
                if httpx.get(ORIGIN+"/health/live",verify=False,trust_env=False).status_code==200:break
            except httpx.HTTPError:pass
            time.sleep(.1)
        else:pytest.fail("Fixture HTTPS server did not start")
        with sync_playwright() as playwright:
            executable=os.environ.get("KNEE_BROWSER_EXECUTABLE")
            if not executable and sys.platform=="win32":
                edge=Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe")
                if edge.exists():executable=str(edge)
            browser=playwright.chromium.launch(executable_path=executable,headless=True)
            evidence={"browser_version":browser.version,"engine":"Chromium","executable":Path(executable).name if executable else "Playwright Chromium",
                      "os":sys.platform,"tls":"temporary fixture certificate; browser ignores certificate errors",
                      "physical_device":False,"data":"synthetic; handwritten forest fixtures"}
            (PROJECT/"evidence"/"browser-environment.json").write_text(json.dumps(evidence,indent=2),encoding="utf-8")
            yield browser,root
            browser.close()
    finally:
        server.terminate()
        try:server.wait(timeout=5)
        except subprocess.TimeoutExpired:server.kill();server.wait()


@pytest.fixture
def page(browser_runtime):
    browser,_=browser_runtime
    context=browser.new_context(ignore_https_errors=True,viewport={"width":1280,"height":900},accept_downloads=True)
    page=context.new_page()
    yield page
    context.close()


def login(page,username="patient_a"):
    page.goto(ORIGIN+"/auth/login")
    page.locator("#username").fill(username)
    page.locator("#password").fill("Correct-test-only-password!")
    page.locator("#sign-in").click()
    page.wait_for_url(ORIGIN+"/")
    page.locator("#identity").filter(has_text="Synthetic").wait_for()


def upload(page):
    page.locator("#recording").set_input_files(PROJECT/"knee_demo"/"web"/"synthetic-example.csv")
    page.locator("#analyse").click()
    page.wait_for_url("**/sessions/*")
    page.locator("#detail-title").filter(has_text="Ready").wait_for(timeout=15000)
    page.locator("#outcome").filter(has_text="Exercise detected").wait_for()
    if not page.locator("#results-panel").evaluate("panel => panel.open"):
        page.locator("#results-panel > summary").click()  # Technical details start collapsed
    return page.url.rsplit("/",1)[-1]


def test_patient_upload_verified_download_and_narrow_layout(page,browser_runtime):
    login(page)
    identifier=upload(page)
    assert page.locator("#summary-groups").inner_text().count("Heel slide")==2
    assert "TEST ONLY" in page.locator("#applicability").inner_text()
    page.locator("#verify-download").click()
    page.locator("#save-download").wait_for(state="visible")
    assert "SHA-256 verified" in page.locator("#download-state").inner_text()
    with page.expect_download() as info:page.locator("#save-download").click()
    assert info.value.suggested_filename=="results.csv"
    saved=Path(info.value.path()).read_bytes()
    assert saved.startswith(b"row_type,session_id") and saved.endswith(b"\r\n")
    page.set_viewport_size({"width":390,"height":844})
    assert page.locator("#results-panel").evaluate("panel => panel.open")  # wide tables scroll inside, not the page
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    # Internal layout inspection only. Screenshots are not deliverable artifacts.
    page.screenshot(path=str(browser_runtime[1]/"detail-mobile.png"),full_page=True)
    page.set_viewport_size({"width":1280,"height":900})
    page.screenshot(path=str(browser_runtime[1]/"detail-desktop.png"),full_page=True)


def test_html_and_corrupt_download_never_offer_save(page):
    login(page);upload(page)
    page.route("**/v1/files/*/content",lambda route:route.fulfill(status=200,content_type="text/html",body="<html>login</html>"))
    page.locator("#verify-download").click()
    page.locator("#download-state").filter(has_text="Download incomplete").wait_for()
    assert page.locator("#save-download").is_hidden()
    page.unroute("**/v1/files/*/content")
    page.route("**/v1/files/*/content",lambda route:route.fulfill(status=200,content_type="text/csv",body="corrupt"))
    page.locator("#verify-download").click()
    page.locator("#download-state").filter(has_text="Length or SHA-256").wait_for()
    assert page.locator("#save-download").is_hidden()


def test_lost_upload_response_reconciles_without_reupload(page):
    login(page)
    count=[]
    def lose_response(route):
        count.append(1)
        route.fetch(post_data=(PROJECT/"knee_demo"/"web"/"synthetic-example.csv").read_bytes())
        route.abort("connectionfailed")
    page.route("**/v1/sessions/*/source",lose_response)
    upload(page)
    assert len(count)==1
    assert page.locator("#detail-error").inner_text()==""


def test_lost_create_response_reuses_same_key(page):
    login(page)
    keys=[]
    def first_response_lost(route):
        keys.append(route.request.headers["idempotency-key"])
        if len(keys)==1:
            route.fetch();route.abort("connectionfailed")
        else:route.continue_()
    page.route("**/v1/sessions",first_response_lost)
    page.locator("#recording").set_input_files(PROJECT/"knee_demo"/"web"/"synthetic-example.csv")
    page.locator("#analyse").click()
    page.locator("#upload-error").filter(has_text="fetch").wait_for()
    page.locator("#analyse").click()
    page.wait_for_url("**/sessions/*")
    page.locator("#detail-title").filter(has_text="Ready").wait_for(timeout=15000)
    assert len(keys)==2 and keys[0]==keys[1]


def test_therapist_is_read_only_and_logout_clears_access(page):
    login(page,"therapist")
    assert page.locator("#upload-panel").is_hidden()
    page.get_by_role("link",name="Synthetic patient A",exact=True).click()
    page.wait_for_url("**/patients/*")
    page.get_by_role("link",name="Open session").first.click()
    page.locator("#detail-title").filter(has_text="Ready").wait_for(timeout=15000)
    assert page.locator("#retry-panel").is_hidden()
    url=page.url
    page.set_viewport_size({"width":390,"height":844})
    for path in (url,ORIGIN+"/monitoring"):
        page.goto(path);page.wait_for_load_state("networkidle")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"),path
    page.set_viewport_size({"width":1280,"height":900})
    page.locator("#logout").click()
    page.wait_for_url("**/auth/login")
    page.goto(url)
    page.wait_for_url("**/auth/login")

