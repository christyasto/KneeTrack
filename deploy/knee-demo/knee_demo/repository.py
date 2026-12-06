"""SQLite repository. Short transactions own state, quota and reservation changes."""
import contextlib
import json
import shutil
import sqlite3
import time
from pathlib import Path

from .common import AppError, canonical, new_id, utc_now, utc_from_epoch

OPEN = ("draft", "uploading", "upload_failed", "verifying", "processing")
ACTIVE = ("uploading", "verifying", "processing")
DDL = """
CREATE TABLE IF NOT EXISTS users(
 id TEXT PRIMARY KEY, username TEXT NOT NULL UNIQUE, password_hash TEXT NOT NULL,
 role TEXT NOT NULL CHECK(role IN ('patient','physiotherapist')),
 display_name TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 1);
CREATE TABLE IF NOT EXISTS assignments(
 therapist_id TEXT NOT NULL REFERENCES users(id), patient_id TEXT NOT NULL REFERENCES users(id),
 PRIMARY KEY(therapist_id,patient_id));
CREATE TABLE IF NOT EXISTS browser_sessions(
 sid TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES users(id),
 csrf TEXT NOT NULL, created REAL NOT NULL, last_seen REAL NOT NULL, expires REAL NOT NULL,
 revoked INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS login_failures(key TEXT NOT NULL, occurred REAL NOT NULL);
CREATE INDEX IF NOT EXISTS login_failure_lookup ON login_failures(key,occurred);
CREATE TABLE IF NOT EXISTS sessions(
 id TEXT PRIMARY KEY, patient_id TEXT NOT NULL REFERENCES users(id),
 recorded_at TEXT, created_at TEXT NOT NULL, effective_at TEXT NOT NULL, expires REAL NOT NULL,
 descriptor TEXT NOT NULL, input_format TEXT NOT NULL, status TEXT NOT NULL,
 attempt TEXT, generation TEXT, source_name TEXT, source_complete INTEGER NOT NULL DEFAULT 0, versions TEXT, error TEXT,
 warnings TEXT NOT NULL DEFAULT '[]', summary TEXT,
 reserved INTEGER NOT NULL DEFAULT 0, storage_reserved INTEGER NOT NULL DEFAULT 0,
 job_state TEXT, queued_at REAL, run_at REAL, job_token TEXT);
CREATE INDEX IF NOT EXISTS session_history ON sessions(patient_id,effective_at DESC,id DESC);
CREATE TABLE IF NOT EXISTS replays(
 user_id TEXT NOT NULL, operation TEXT NOT NULL, key TEXT NOT NULL,
 fingerprint TEXT NOT NULL, session_id TEXT NOT NULL REFERENCES sessions(id), created REAL NOT NULL,
 PRIMARY KEY(user_id,operation,key));
CREATE TABLE IF NOT EXISTS predictions(
 session_id TEXT NOT NULL REFERENCES sessions(id), ordinal INTEGER NOT NULL,
 segment_id TEXT NOT NULL, side TEXT NOT NULL, payload TEXT NOT NULL,
 PRIMARY KEY(session_id,ordinal), UNIQUE(session_id,segment_id,side));
CREATE TABLE IF NOT EXISTS files(
 id TEXT PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions(id), kind TEXT NOT NULL,
 path TEXT NOT NULL, size_bytes INTEGER NOT NULL, sha256 TEXT NOT NULL, created_at TEXT NOT NULL,
 UNIQUE(session_id,kind));
CREATE TABLE IF NOT EXISTS audit(
 id TEXT PRIMARY KEY, occurred TEXT NOT NULL, action TEXT NOT NULL, subject_id TEXT, context TEXT NOT NULL);
PRAGMA user_version=1;
"""


class Repository:
    def __init__(self, settings):
        self.settings = settings
        self.root = settings.data_dir
        for name in ["sources", "staging", "results", "work"]:
            (self.root / name).mkdir(parents=True, exist_ok=True)
        self.database = self.root / "knee.sqlite3"
        with self.connect() as connection:
            connection.executescript(DDL)

    def connect(self):
        connection = sqlite3.connect(self.database, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=FULL")
        connection.execute("PRAGMA busy_timeout=10000")
        return connection

    @contextlib.contextmanager
    def transaction(self):
        connection = self.connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            yield connection
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    def one(self, sql, args=()):
        with contextlib.closing(self.connect()) as connection:
            row = connection.execute(sql, args).fetchone()
            return dict(row) if row else None

    def all(self, sql, args=()):
        with contextlib.closing(self.connect()) as connection:
            return [dict(row) for row in connection.execute(sql, args).fetchall()]

    def audit(self, connection, action, subject_id=None, context=None):
        connection.execute("INSERT INTO audit VALUES(?,?,?,?,?)",
                           (new_id(), utc_now(), action, subject_id, canonical(context or {})))

    def expire(self):
        now = time.time()
        with self.transaction() as connection:
            expired = connection.execute(
                "SELECT id FROM sessions WHERE status IN ('draft','upload_failed') AND expires<=?", (now,)).fetchall()
            for row in expired:
                connection.execute("UPDATE sessions SET status='expired',reserved=0,storage_reserved=0 WHERE id=?", (row["id"],))
                self.audit(connection, "session_expired", row["id"])
        return len(expired)

    def recover(self):
        error = AppError("PROCESSING_INTERRUPTED", "Server work was interrupted. Submit a new session after recovery.", 500).record()
        with self.transaction() as connection:
            rows = connection.execute("SELECT id FROM sessions WHERE status IN ('uploading','verifying','processing')").fetchall()
            connection.execute(
                "UPDATE sessions SET status='failed',reserved=0,storage_reserved=0,job_state='failed',error=?,job_token=NULL "
                "WHERE status IN ('uploading','verifying','processing')", (canonical(error),))
            for row in rows:
                self.audit(connection, "processing_interrupted", row["id"])
        # Only known incomplete staging is eligible for automatic deletion.
        for partial in (self.root / "staging").glob("*.part"):
            identifier = partial.name.split(".")[0]
            row = self.one("SELECT source_complete FROM sessions WHERE id=?", (identifier,))
            if row is None or not row["source_complete"]:
                partial.unlink()
        self.expire()

    def user(self, user_id):
        return self.one("SELECT * FROM users WHERE id=? AND active=1", (user_id,))

    def provision(self, username, password_hash, role, display_name):
        if role not in ("patient", "physiotherapist"):
            raise ValueError("Unsupported role")
        with self.transaction() as connection:
            existing = connection.execute("SELECT id,role FROM users WHERE username=?", (username,)).fetchone()
            if existing:
                if existing["role"] != role:
                    raise ValueError("Provision does not change an existing role")
                identifier = existing["id"]
                connection.execute("UPDATE users SET password_hash=?,display_name=?,active=1 WHERE id=?",
                                   (password_hash, display_name, identifier))
                connection.execute("UPDATE browser_sessions SET revoked=1 WHERE user_id=?", (identifier,))
            else:
                identifier = new_id()
                connection.execute("INSERT INTO users(id,username,password_hash,role,display_name) VALUES(?,?,?,?,?)",
                                   (identifier, username, password_hash, role, display_name))
            self.audit(connection, "account_provisioned", identifier)
        return identifier

    def assign(self, therapist, patient, revoke=False):
        therapist_user, patient_user = self.user(therapist), self.user(patient)
        if not therapist_user or therapist_user["role"] != "physiotherapist" or not patient_user or patient_user["role"] != "patient":
            raise ValueError("Select an active therapist and patient")
        with self.transaction() as connection:
            if revoke:
                connection.execute("DELETE FROM assignments WHERE therapist_id=? AND patient_id=?", (therapist, patient))
            else:
                connection.execute("INSERT OR IGNORE INTO assignments VALUES(?,?)", (therapist, patient))
            self.audit(connection, "assignment_revoked" if revoke else "assignment_added", patient, {"therapist_id": therapist})

    def require_patient_access(self, user, patient_id):
        if user["role"] == "patient":
            allowed = user["id"] == patient_id
        else:
            allowed = self.one("SELECT 1 FROM assignments a JOIN users u ON u.id=a.patient_id "
                               "WHERE a.therapist_id=? AND a.patient_id=? AND u.active=1", (user["id"], patient_id))
        if not allowed:
            raise AppError("NOT_FOUND", "The resource is unavailable to this account.", 404)

    def session(self, identifier, user=None):
        row = self.one("SELECT * FROM sessions WHERE id=?", (identifier,))
        if not row:
            raise AppError("NOT_FOUND", "The resource is unavailable to this account.", 404)
        if user is not None:
            self.require_patient_access(user, row["patient_id"])
        return row

    def file(self, identifier, user):
        row = self.one("SELECT f.*,s.patient_id,s.status FROM files f JOIN sessions s ON s.id=f.session_id WHERE f.id=?", (identifier,))
        if not row or row["status"] != "ready":
            raise AppError("NOT_FOUND", "The resource is unavailable to this account.", 404)
        self.require_patient_access(user, row["patient_id"])
        return row

    def create_session(self, user, body, key, fingerprint):
        self.expire()
        now = time.time()
        with self.transaction() as connection:
            replay = connection.execute("SELECT * FROM replays WHERE user_id=? AND operation='create' AND key=?",
                                        (user["id"], key)).fetchone()
            if replay:
                if replay["fingerprint"] != fingerprint:
                    raise AppError("IDEMPOTENCY_CONFLICT", "That idempotency key already names a different submission.", 409)
                return dict(connection.execute("SELECT * FROM sessions WHERE id=?", (replay["session_id"],)).fetchone())
            count = connection.execute("SELECT count(*) FROM sessions WHERE patient_id=? AND status IN "
                                       "('draft','uploading','upload_failed','verifying','processing')", (user["id"],)).fetchone()[0]
            if count >= self.settings.open_sessions:
                raise AppError("OPEN_SESSION_LIMIT", "Finish an open session or ask the operator to reset abandoned drafts.", 429, True,
                               {"limit": self.settings.open_sessions})
            self.capacity(connection, body["file"]["size_bytes"])
            identifier, created = new_id(), utc_now()
            connection.execute(
                "INSERT INTO sessions(id,patient_id,recorded_at,created_at,effective_at,expires,descriptor,input_format,status) "
                "VALUES(?,?,?,?,?,?,?,?, 'draft')",
                (identifier, user["id"], body["recorded_at"], created, body["recorded_at"] or created,
                 now + self.settings.upload_expiry_seconds, canonical(body["file"]), body["input_format"]))
            connection.execute("INSERT INTO replays VALUES(?, 'create', ?,?,?,?)",
                               (user["id"], key, fingerprint, identifier, now))
            self.audit(connection, "session_created", identifier)
            return dict(connection.execute("SELECT * FROM sessions WHERE id=?", (identifier,)).fetchone())

    def data_bytes(self):
        # DB/log margin is separate; private work/candidates are counted.
        return sum(p.stat().st_size for name in ["sources", "staging", "results", "work"]
                   for p in (self.root / name).rglob("*") if p.is_file())

    def capacity(self, connection, declared_size):
        pending = connection.execute("SELECT COALESCE(sum(reserved),0) FROM sessions").fetchone()[0]
        if pending >= self.settings.pending_slots:
            raise AppError("SERVICE_BUSY", "The pending upload/analysis slots are full. Check status and retry later.", 503, True)
        held = connection.execute("SELECT COALESCE(sum(storage_reserved),0) FROM sessions").fetchone()[0]
        reservation = declared_size + 2 * self.settings.max_result_bytes + 32 * 1024 * 1024
        if self.data_bytes() + held + reservation > self.settings.data_cap_bytes:
            raise AppError("STORAGE_CAPACITY_REACHED", "Storage cannot admit another upload. Contact the operator; existing data are retained.", 503)
        if shutil.disk_usage(self.root).free < reservation + self.settings.disk_margin_bytes:
            raise AppError("STORAGE_CAPACITY_REACHED", "The data volume has insufficient free space. Contact the operator.", 503)
        return reservation

    def claim_upload(self, identifier, user, generation, analysis_ready):
        self.expire()
        with self.transaction() as connection:
            row = dict(connection.execute("SELECT * FROM sessions WHERE id=?", (identifier,)).fetchone())
            if row["patient_id"] != user["id"]:
                raise AppError("NOT_FOUND", "The resource is unavailable to this account.", 404)
            if row["status"] in ("verifying", "processing", "ready"):
                return row, None
            if row["status"] == "uploading":
                raise AppError("UPLOAD_IN_PROGRESS", "A writer is already receiving this file. Check status.", 409, True)
            if row["status"] == "expired":
                raise AppError("SESSION_EXPIRED", "This unfinished session has expired. Create a new session.", 410)
            if row["status"] not in ("draft", "upload_failed"):
                raise AppError("INVALID_STATE", "This session cannot receive another upload. Create a new session.", 409)
            if not analysis_ready:
                raise AppError("MODEL_UNAVAILABLE", "New analysis is unavailable. Historical results remain readable.", 503)
            declared = json.loads(row["descriptor"])["size_bytes"]
            reservation = self.capacity(connection, declared)
            attempt = new_id()
            connection.execute(
                "UPDATE sessions SET status='uploading',attempt=?,generation=?,reserved=1,storage_reserved=?,source_complete=0,error=NULL WHERE id=?",
                (attempt, generation, reservation, identifier))
            self.audit(connection, "upload_started", identifier)
            row.update(status="uploading", attempt=attempt, generation=generation, error=None)
            return row, attempt

    def mark_received_complete(self, identifier, attempt):
        with self.transaction() as connection:
            return bool(connection.execute("UPDATE sessions SET source_complete=1 WHERE id=? AND attempt=? AND status='uploading'",
                                           (identifier, attempt)).rowcount)

    def upload_end(self, identifier, attempt, status, error=None, source_name=None, versions=None):
        with self.transaction() as connection:
            current = connection.execute("SELECT * FROM sessions WHERE id=?", (identifier,)).fetchone()
            if not current or current["status"] != "uploading" or current["attempt"] != attempt:
                return False
            if status == "verifying":
                connection.execute(
                    "UPDATE sessions SET status='verifying',source_name=?,versions=?,job_state='queued',queued_at=?,job_token=? WHERE id=?",
                    (source_name, canonical(versions), time.time(), new_id(), identifier))
            else:
                connection.execute(
                    "UPDATE sessions SET status=?,error=?,reserved=0,storage_reserved=0 WHERE id=?",
                    (status, canonical(error) if error else None, identifier))
            self.audit(connection, status, identifier)
        return True

    def next_job(self, generation):
        with self.transaction() as connection:
            if connection.execute("SELECT 1 FROM sessions WHERE job_state='running' LIMIT 1").fetchone():
                return None
            queued = connection.execute("SELECT * FROM sessions WHERE job_state='queued' AND generation=? ORDER BY queued_at,id LIMIT 1",
                                        (generation,)).fetchone()
            if not queued:
                return None
            row = dict(queued)
            if time.time() - row["queued_at"] > self.settings.queue_seconds:
                error = AppError("QUEUE_TIMEOUT", "Analysis did not start within the queue deadline. Create a new session.", 500).record()
                connection.execute("UPDATE sessions SET status='failed',job_state='failed',reserved=0,storage_reserved=0,error=? WHERE id=?",
                                   (canonical(error), row["id"]))
                self.audit(connection, "queue_timeout", row["id"])
                return None
            start = time.time()
            connection.execute("UPDATE sessions SET job_state='running',run_at=?,reserved=0 WHERE id=?", (start, row["id"]))
            self.audit(connection, "job_started", row["id"])
            row.update(job_state="running", run_at=start)
            return row

    def mark_processing(self, row):
        with self.transaction() as connection:
            updated = connection.execute(
                "UPDATE sessions SET status='processing' WHERE id=? AND job_token=? AND generation=? "
                "AND status='verifying' AND job_state='running'",
                (row["id"], row["job_token"], row["generation"])).rowcount
            if updated:
                self.audit(connection, "processing", row["id"])
            return bool(updated)

    def fail_job(self, row, error, rejected=False):
        with self.transaction() as connection:
            updated = connection.execute(
                "UPDATE sessions SET status=?,job_state='failed',reserved=0,storage_reserved=0,error=? "
                "WHERE id=? AND job_token=? AND generation=? AND job_state='running' AND status IN ('verifying','processing')",
                ("rejected" if rejected else "failed", canonical(error), row["id"], row["job_token"], row["generation"])).rowcount
            if updated:
                self.audit(connection, error["code"], row["id"])
            return bool(updated)

    def publish(self, row, predictions, summary, warnings, file_record):
        with self.transaction() as connection:
            current = connection.execute("SELECT * FROM sessions WHERE id=?", (row["id"],)).fetchone()
            if (not current or current["job_token"] != row["job_token"] or current["generation"] != row["generation"] or
                    current["status"] != "processing" or current["job_state"] != "running" or
                    time.time() - current["run_at"] >= self.settings.job_seconds):
                raise AppError("PROCESSING_INTERRUPTED", "Publication was fenced after interrupted or expired work.", 500)
            for prediction in predictions:
                connection.execute("INSERT INTO predictions VALUES(?,?,?,?,?)",
                                   (row["id"], prediction["ordinal"], prediction["segment_id"], prediction["side"], canonical(prediction)))
            connection.execute("INSERT INTO files VALUES(?,?,?,?,?,?,?)",
                               (file_record["id"], row["id"], "results_csv", file_record["path"],
                                file_record["size_bytes"], file_record["sha256"], file_record["created_at"]))
            connection.execute(
                "UPDATE sessions SET status='ready',job_state='done',storage_reserved=0,summary=?,warnings=?,error=NULL WHERE id=?",
                (canonical(summary), canonical(warnings), row["id"]))
            self.audit(connection, "ready", row["id"], {"segment_count": len(predictions)})

    def file_resource(self, row):
        return {"id": row["id"], "kind": "results_csv", "name": "results.csv",
                "size_bytes": row["size_bytes"], "sha256": row["sha256"],
                "media_type": "text/csv; charset=utf-8", "created_at": row["created_at"],
                "download_path": f"/v1/files/{row['id']}/content"}

    def session_resource(self, row, user, analysis_ready):
        versions = json.loads(row["versions"]) if row["versions"] else {}
        files = self.all("SELECT * FROM files WHERE session_id=?", (row["id"],)) if row["status"] == "ready" else []
        can_retry = (user["role"] == "patient" and user["id"] == row["patient_id"] and
                     row["status"] in ("draft", "upload_failed") and row["expires"] > time.time() and analysis_ready)
        if can_retry:
            try:
                with self.transaction() as connection:
                    self.capacity(connection, json.loads(row["descriptor"])["size_bytes"])
            except AppError:
                can_retry = False
        return {
            "id": row["id"], "owner_patient_id": row["patient_id"], "recorded_at": row["recorded_at"],
            "created_at": row["created_at"], "status": row["status"], "input_format": row["input_format"],
            "expected_file": json.loads(row["descriptor"]), "source_upload_path": f"/v1/sessions/{row['id']}/source",
            "expires_at": utc_from_epoch(row["expires"]), "can_retry_upload": can_retry,
            "processing_version": versions.get("processing_version"),
            "feature_schema_version": versions.get("feature_schema_version"),
            "model_bundle_version": versions.get("model_bundle_version"),
            "regression_target": versions.get("regression_target"),
            "summary": json.loads(row["summary"]) if row["status"] == "ready" else None,
            "warnings": json.loads(row["warnings"]), "error": json.loads(row["error"]) if row["error"] else None,
            "files": [self.file_resource(file) for file in files],
        }

