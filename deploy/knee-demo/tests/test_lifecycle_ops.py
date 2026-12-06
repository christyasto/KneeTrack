import hashlib
import json
import time
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from knee_demo.app import create_app
from knee_demo.auth import PASSWORDS
from knee_demo.common import AppError, digest_json, new_id
from knee_demo.operator import reset_sessions, restore, snapshot, verify_archive
from knee_demo.repository import Repository
from tests.conftest import sign_in
from tests.fixtures import raw_csv
from tests.test_api import create, headers, put, settled


def descriptor():
    data=raw_csv()
    return {"recorded_at":None,"input_format":"raw_brace_csv_v1",
            "file":{"name":"synthetic.csv","size_bytes":len(data),"sha256":hashlib.sha256(data).hexdigest()}}


def test_nine_pending_excludes_running(settings):
    repository=Repository(settings);generation=new_id()
    actors=[repository.user(repository.provision("queue"+str(i),"not-used","patient","queue")) for i in range(4)]
    rows=[]
    for index in range(10):
        body=descriptor();actor=actors[index//3]
        row=repository.create_session(actor,body,new_id(),digest_json(body))
        rows.append((row,actor))
    for row,actor in rows[:9]: repository.claim_upload(row["id"],actor,generation,True)
    with pytest.raises(AppError,match="SERVICE_BUSY"):
        repository.claim_upload(rows[9][0]["id"],rows[9][1],generation,True)
    row=repository.session(rows[0][0]["id"])
    assert repository.upload_end(row["id"],row["attempt"],"verifying",source_name="test.csv",versions={})
    running=repository.next_job(generation);assert running["id"]==row["id"]
    repository.claim_upload(rows[9][0]["id"],rows[9][1],generation,True)
    counters=repository.one("SELECT sum(reserved) pending,sum(job_state='running') running FROM sessions")
    assert counters=={"pending":9,"running":1}


def test_queue_timeout_and_stale_publication(settings):
    repository=Repository(settings)
    actor=repository.user(repository.provision("queue","x","patient","queue"))
    body=descriptor();row=repository.create_session(actor,body,new_id(),digest_json(body))
    row,attempt=repository.claim_upload(row["id"],actor,"generation",True)
    repository.upload_end(row["id"],attempt,"verifying",source_name="test.csv",versions={})
    with repository.transaction() as con:con.execute("UPDATE sessions SET queued_at=? WHERE id=?",(time.time()-601,row["id"]))
    assert repository.next_job("generation") is None
    final=repository.session(row["id"]);assert final["status"]=="failed" and json.loads(final["error"])["code"]=="QUEUE_TIMEOUT"
    with pytest.raises(AppError):repository.publish(final,[],{},[],{})
    assert not repository.mark_processing(final)


def test_running_deadline_kills_and_fences(settings,release):
    settings=replace(settings,job_seconds=.1)
    repository=Repository(settings);repository.provision("patient_a",PASSWORDS.hash("Correct-test-only-password!"),"patient","patient_a")
    with TestClient(create_app(settings),base_url="https://testserver") as client:
        actor=sign_in(client);row=create(client,actor).json()
        assert put(client,actor,row,raw_csv()).status_code==202
        final=settled(client,row["id"])
        assert final["status"]=="failed" and final["error"]["code"]=="PROCESSING_TIMEOUT"
        deadline=time.monotonic()+3
        while client.app.state.supervisor.child is not None and time.monotonic()<deadline:time.sleep(.02)
        assert client.app.state.supervisor.child is None
        assert client.get("/v1/sessions/"+row["id"]+"/segments").status_code==409


def test_publication_failure_never_partial_ready(client,monkeypatch):
    import sqlite3
    actor=sign_in(client);row=create(client,actor).json()
    def fail(*args,**kwargs):raise sqlite3.OperationalError("synthetic publication fault")
    monkeypatch.setattr(client.app.state.repo,"publish",fail)
    assert put(client,actor,row,raw_csv()).status_code==202
    final=settled(client,row["id"])
    assert final["status"]=="failed" and final["summary"] is None and final["files"]==[]
    assert client.app.state.repo.one("SELECT count(*) n FROM predictions")["n"]==0


def test_retry_cleanup_failure_disables_retry(client,monkeypatch):
    actor=sign_in(client);row=create(client,actor).json()
    original=Path.unlink
    def fail(path,*args,**kwargs):
        if path.suffix==".part":raise PermissionError("synthetic cleanup fault")
        return original(path,*args,**kwargs)
    monkeypatch.setattr(Path,"unlink",fail)
    response=put(client,actor,row,raw_csv()[:-100]);assert response.status_code==409
    final=client.get("/v1/sessions/"+row["id"]).json()
    assert final["status"]=="failed" and not final["can_retry_upload"]


def test_restart_history_model_unavailable_and_archive(settings,release,tmp_path):
    repository=Repository(settings);patient=repository.provision("patient_a",PASSWORDS.hash("Correct-test-only-password!"),"patient","patient_a")
    with TestClient(create_app(settings),base_url="https://testserver") as client:
        actor=sign_in(client);row=create(client,actor).json()
        put(client,actor,row,raw_csv());ready=settled(client,row["id"]);assert ready["status"]=="ready"
        saved_hash=ready["files"][0]["sha256"]
        draft=create(client,actor).json()
    # Model failure must not hide intact historical results.
    (settings.release_dir/"approval.json").rename(settings.release_dir/"approval.offline.json")
    with TestClient(create_app(settings),base_url="https://testserver") as client:
        actor=sign_in(client)
        assert not client.get("/v1/capabilities").json()["analysis_ready"]
        old=client.get("/v1/sessions/"+ready["id"]).json()
        assert old["files"][0]["sha256"]==saved_hash
        assert hashlib.sha256(client.get(old["files"][0]["download_path"]).content).hexdigest()==saved_hash
        assert create(client,actor).status_code==503
    assert reset_sessions(repository,[draft["id"]],False)["count"]==1
    assert reset_sessions(repository,[draft["id"]],True)["apply"]
    with pytest.raises(ValueError):reset_sessions(repository,[ready["id"]],True)
    destination=tmp_path/"archive"
    assert snapshot(settings,destination,False)["apply"] is False and not destination.exists()
    assert snapshot(settings,destination,True,operator="automated_test")["verified"]
    assert verify_archive(destination)["ready_sessions"]==1
    restored=tmp_path/"restored-data"
    assert restore(destination,restored,False)["apply"] is False
    assert restore(destination,restored,True)["verified"]
    assert list((settings.data_dir/"sources").glob("*.csv"))
    assert list((restored/"results").glob("*.csv"))
    assert repository.session(ready["id"])["status"]=="ready"
    with pytest.raises(ValueError):restore(destination,restored,True)
    (destination/"unexpected.txt").write_text("untracked",encoding="utf-8")
    with pytest.raises(ValueError):verify_archive(destination)


def test_recovery_retains_full_sources(settings):
    repository=Repository(settings)
    actor=repository.user(repository.provision("recovery","unused","patient","recovery"))
    body=descriptor();row=repository.create_session(actor,body,new_id(),digest_json(body))
    row,attempt=repository.claim_upload(row["id"],actor,"old-generation",True)
    partial=settings.data_dir/"staging"/(row["id"]+"."+attempt+".part")
    partial.write_bytes(raw_csv());repository.mark_received_complete(row["id"],attempt)
    repository.recover()
    assert repository.session(row["id"])["status"]=="failed"
    assert partial.exists() and partial.read_bytes()==raw_csv()


def test_live_lock_protects_reset_archive(client,tmp_path):
    actor=sign_in(client);row=create(client,actor).json()
    with pytest.raises(RuntimeError):reset_sessions(client.app.state.repo,[row["id"]],True)
    with pytest.raises(RuntimeError):snapshot(client.app.state.settings,tmp_path/"archive",True)

