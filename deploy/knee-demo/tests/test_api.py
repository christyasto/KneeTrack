import copy
import hashlib
import json
import re
import time
from uuid import uuid4

import pytest

from knee_demo.auth import LOGIN_COOKIE, SESSION_COOKIE
from knee_demo.common import AppError, new_id
from tests.conftest import sign_in
from tests.fixtures import raw_csv


def headers(actor,**extra):
    return {"Origin":"https://testserver","X-CSRF-Token":actor["csrf_token"],**extra}


def create(client,actor,data=None,key=None,**changes):
    data=data if data is not None else raw_csv()
    body={"recorded_at":None,"input_format":"raw_brace_csv_v1",
          "file":{"name":"synthetic.csv","size_bytes":len(data),"sha256":hashlib.sha256(data).hexdigest()}}
    body.update(changes)
    return client.post("/v1/sessions",json=body,headers=headers(actor,**{"Idempotency-Key":key or str(uuid4())}))


def put(client,actor,session,data):
    return client.put(session["source_upload_path"],content=data,
                      headers=headers(actor,**{"Content-Type":"application/octet-stream"}))


def settled(client,identifier,timeout=12):
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        response=client.get("/v1/sessions/"+identifier)
        assert response.status_code==200,response.text
        body=response.json()
        if body["status"] in ["ready","failed","rejected","expired"]:return body
        time.sleep(.03)
    pytest.fail("Session did not reach a terminal state")


def test_complete_two_role_journey_and_revocation(client):
    actor=sign_in(client)
    assert client.get("/v1/capabilities").json()["analysis_ready"]
    response=create(client,actor);assert response.status_code==201,response.text
    session=response.json()
    assert put(client,actor,session,raw_csv()).status_code==202
    ready=settled(client,session["id"]);assert ready["status"]=="ready",ready
    assert ready["summary"]["outcome"]=="exercise_detected"
    assert sum(g["repetition_count"] for g in ready["summary"]["groups"])==2
    rows=client.get("/v1/sessions/"+session["id"]+"/segments").json()["items"]
    assert len(rows)==10 and sum(r["flexion"]["status"]=="predicted" for r in rows)==2
    file=client.get("/v1/files/"+ready["files"][0]["id"]).json()
    content=client.get(file["download_path"]);assert content.status_code==200
    assert len(content.content)==file["size_bytes"] and hashlib.sha256(content.content).hexdigest()==file["sha256"]
    assert put(client,actor,ready,b"changed replacement").status_code==200
    assert client.get(file["download_path"]).content==content.content
    other=sign_in(client,"patient_b")
    assert client.get("/v1/sessions/"+session["id"]).status_code==404
    assert client.get(file["download_path"]).status_code==404
    therapist=sign_in(client,"therapist")
    assert [x["patient_id"] for x in client.get("/v1/patients").json()["items"]]==[actor["user_id"]]
    assert client.get("/v1/sessions/"+session["id"]).status_code==200
    assert create(client,therapist).status_code==403
    assert put(client,therapist,session,raw_csv()).status_code==403
    client.app.state.repo.assign(therapist["user_id"],actor["user_id"],revoke=True)
    assert client.get(file["download_path"]).status_code==404


def test_partial_then_entire_file_retry(client):
    actor=sign_in(client);session=create(client,actor).json()
    response=put(client,actor,session,raw_csv()[:-100])
    assert response.status_code==409,response.text
    row=client.get("/v1/sessions/"+session["id"]).json()
    assert row["status"]=="upload_failed" and row["can_retry_upload"] and row["summary"] is None
    assert not list(client.app.state.settings.data_dir.joinpath("staging").glob("*.part"))
    assert put(client,actor,row,raw_csv()).status_code==202
    ready=settled(client,row["id"]);assert ready["status"]=="ready",ready
    assert client.app.state.repo.one("SELECT count(*) n FROM files WHERE session_id=?",(row["id"],))["n"]==1


@pytest.mark.parametrize("kind",["wrong_hash","late_bad_row"])
def test_full_invalid_upload_retained_no_inference(client,kind):
    actor=sign_in(client);data=raw_csv()
    if kind=="late_bad_row":data+=b"bad,final,row\r\n"
    session=create(client,actor,data).json()
    uploaded=data.replace(b"100.0",b"101.0",1) if kind=="wrong_hash" else data
    assert len(uploaded)==len(data)
    assert put(client,actor,session,uploaded).status_code==202
    final=settled(client,session["id"])
    assert final["status"]=="rejected",final
    assert final["summary"] is None and final["files"]==[]
    assert final["error"]["code"]==("FILE_INTEGRITY_MISMATCH" if kind=="wrong_hash" else "CSV_INVALID")
    assert len(list(client.app.state.settings.data_dir.joinpath("sources").glob("*.csv")))==1
    assert client.app.state.repo.one("SELECT count(*) n FROM predictions")["n"]==0


def test_overrun_is_terminal(client):
    actor=sign_in(client);session=create(client,actor).json()
    response=put(client,actor,session,raw_csv()+b"x")
    assert response.status_code==413
    assert client.get("/v1/sessions/"+session["id"]).json()["status"]=="rejected"


def test_idempotency_quota_and_schema(client):
    actor=sign_in(client);key=str(uuid4())
    first=create(client,actor,key=key)
    assert first.status_code==201
    assert create(client,actor,key=key).json()["id"]==first.json()["id"]
    assert create(client,actor,key=key,recorded_at="2026-11-15T00:00:00Z").status_code==409
    assert create(client,actor,extra_field=True).status_code==422
    assert create(client,actor,input_format="prepared_features_v1").status_code==422
    for _ in range(2):assert create(client,actor).status_code==201
    assert create(client,actor).status_code==429
    assert create(client,actor,key=key).json()["id"]==first.json()["id"]
    response=client.post("/v1/sessions",content=b"x"*65537,headers=headers(actor,**{"Content-Type":"application/json"}))
    assert response.status_code==413


def test_auth_csrf_logout_and_cookie_flags(client):
    assert client.get("/v1/me").status_code==401
    page=client.get("/auth/login")
    assert all(x in page.headers["set-cookie"].lower() for x in ["secure","httponly","samesite=lax","path=/"])
    assert client.post("/auth/login",json={"username":"patient_a","password":"x"}).status_code==403
    actor=sign_in(client)
    response=client.post("/v1/sessions",json={},headers={"Origin":"https://other.example"})
    assert response.status_code in [403,422]
    session=create(client,actor).json()
    response=client.put(session["source_upload_path"],content=raw_csv(),headers={"Origin":"https://testserver","Content-Type":"application/octet-stream"})
    assert response.status_code==403
    assert client.post("/auth/logout",headers=headers(actor)).status_code==204
    assert client.get("/v1/me").status_code==401


def test_login_throttle(client):
    page=client.get("/auth/login")
    token=re.search(r'id="login-csrf" value="([^"]+)"',page.text).group(1)
    for _ in range(5):
        assert client.post("/auth/login",json={"username":"unknown","password":"wrong"},
                           headers={"Origin":"https://testserver","X-CSRF-Token":token}).status_code==401
    response=client.post("/auth/login",json={"username":"unknown","password":"wrong"},
                         headers={"Origin":"https://testserver","X-CSRF-Token":token})
    assert response.status_code==429 and int(response.headers["retry-after"])>0


def test_filters_cursor_and_current_account(client):
    actor=sign_in(client)
    sessions=[create(client,actor).json() for _ in range(3)]
    first=client.get("/v1/sessions?limit=1").json()
    assert len(first["items"])==1 and first["next_cursor"]
    second=client.get("/v1/sessions",params={"limit":1,"cursor":first["next_cursor"]}).json()
    assert second["items"][0]["id"]!=first["items"][0]["id"]
    assert client.get("/v1/sessions?limit=0").status_code==422
    assert client.get("/v1/sessions?recorded_from=2026-11-15").status_code==422
    assert client.get("/v1/sessions?extra=x").status_code==422
    assert client.get("/v1/sessions/"+sessions[0]["id"]+"/segments").status_code==409
    other=sign_in(client,"patient_b")
    assert client.get("/v1/sessions",params={"cursor":first["next_cursor"]}).status_code==422
    client.app.state.repo.provision("patient_b",client.app.state.repo.one("SELECT password_hash FROM users WHERE id=?",(other["user_id"],))["password_hash"],"patient","changed")
    assert client.get("/v1/me").status_code==401


def test_history_fractional_seconds_and_date_boundaries(client):
    actor=sign_in(client)
    older=create(client,actor,recorded_at="2026-11-15T00:00:00Z").json()
    newer=create(client,actor,recorded_at="2026-11-15T08:00:00.500000+08:00").json()
    page=client.get("/v1/sessions").json()
    assert [s["id"] for s in page["items"]]==[newer["id"],older["id"]]
    assert len(client.get("/v1/sessions",params={"recorded_from":"2026-11-15T00:00:00Z"}).json()["items"])==2
    bounded=client.get("/v1/sessions",params={"recorded_to":"2026-11-15T00:00:00.500000Z"}).json()
    assert [s["id"] for s in bounded["items"]]==[older["id"]]


def test_exclusive_writer_and_pre_body_capacity(client):
    actor=sign_in(client);session=create(client,actor).json()
    repository=client.app.state.repo; generation=client.app.state.generation
    row,attempt=repository.claim_upload(session["id"],repository.user(actor["user_id"]),generation,True)
    assert put(client,actor,session,raw_csv()).status_code==409
    assert not repository.upload_end(session["id"],"stale-attempt","upload_failed")
    repository.upload_end(session["id"],attempt,"upload_failed")
    # Fill the reservation counter in a test transaction, without running jobs.
    with repository.transaction() as con:
        con.execute("UPDATE sessions SET reserved=9 WHERE id=?",(session["id"],))
    consumed=[]
    def stream():
        consumed.append(True)
        yield raw_csv()
    response=client.put(session["source_upload_path"],content=stream(),
                        headers=headers(actor,**{"Content-Type":"application/octet-stream"}))
    assert response.status_code==503,response.text
    assert response.json()["error"]["code"]=="SERVICE_BUSY" and response.headers["retry-after"]=="5"
    assert not consumed


def test_storage_cap_preserves_history(client):
    from dataclasses import replace
    actor=sign_in(client);session=create(client,actor).json()
    repository=client.app.state.repo;repository.settings=replace(repository.settings,data_cap_bytes=1)
    response=put(client,actor,session,raw_csv())
    assert response.status_code==503 and response.json()["error"]["code"]=="STORAGE_CAPACITY_REACHED"
    assert client.get("/v1/sessions/"+session["id"]).json()["status"]=="draft"


def test_valid_negative_diagnostic_is_downloadable(client):
    actor=sign_in(client);data=raw_csv(negative_only=True);session=create(client,actor,data).json()
    assert put(client,actor,session,data).status_code==202
    final=settled(client,session["id"])
    assert final["status"]=="ready" and final["summary"]["outcome"]=="none_detected",final
    assert final["summary"]["groups"]==[] and len(final["files"])==1
    assert client.get(final["files"][0]["download_path"]).status_code==200

@pytest.mark.parametrize("defect",["expired","issuer","audience","algorithm","revoked","idle","disabled"])
def test_invalid_auth_claims_and_current_state(client,defect):
    import jwt
    actor=sign_in(client);settings=client.app.state.settings
    token=client.cookies.get(SESSION_COOKIE)
    claims=jwt.decode(token,settings.signing_secret,algorithms=["HS256"],audience=settings.audience,issuer=settings.issuer)
    if defect=="expired":claims["iat"]-=86400;claims["exp"]-=86400
    if defect=="issuer":claims["iss"]="other"
    if defect=="audience":claims["aud"]="other"
    if defect in ["revoked","idle","disabled"]:
        with client.app.state.repo.transaction() as con:
            if defect=="revoked":con.execute("UPDATE browser_sessions SET revoked=1 WHERE sid=?",(claims["sid"],))
            if defect=="idle":con.execute("UPDATE browser_sessions SET last_seen=? WHERE sid=?",(time.time()-3601,claims["sid"]))
            if defect=="disabled":con.execute("UPDATE users SET active=0 WHERE id=?",(actor["user_id"],))
    else:
        altered=jwt.encode(claims,settings.signing_secret,algorithm="HS384" if defect=="algorithm" else "HS256")
        client.cookies.set(SESSION_COOKIE,altered,domain="testserver.local",path="/")
    assert client.get("/v1/me").status_code==401


def test_exact_twenty_mib_transfer_and_analysis(client):
    from tests.fixtures import transport_csv
    actor=sign_in(client);data=transport_csv(20*1024*1024)
    session=create(client,actor,data).json()
    assert put(client,actor,session,data).status_code==202
    final=settled(client,session["id"],timeout=20)
    assert final["status"]=="ready",final
    assert final["summary"]["outcome"]=="exercise_detected"
    assert final["expected_file"]["size_bytes"]==20*1024*1024


def test_eight_of_ten_mib_never_reaches_verification(client):
    from tests.fixtures import transport_csv
    actor=sign_in(client);data=transport_csv(10*1024*1024)
    session=create(client,actor,data).json()
    response=put(client,actor,session,data[:8*1024*1024])
    assert response.status_code==409
    state=client.get("/v1/sessions/"+session["id"]).json()
    assert state["status"]=="upload_failed" and state["summary"] is None
    assert client.app.state.repo.session(session["id"])["job_state"] is None


