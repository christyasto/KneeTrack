"""Same-origin FastAPI application, R5 routes and four browser screens."""
import asyncio
import contextlib
import html
import json
import logging
import os
import sqlite3
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID

from fastapi import FastAPI, Request, WebSocket
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles

from .auth import (LOGIN_COOKIE, SESSION_COOKIE, authenticate, cursor_decode, cursor_encode, identity,
                   issue_challenge, require_patient, validate_login_csrf, verify_credentials)
from .bundle import admit_release
from .common import AppError, ServiceLock, canonical, digest_json, new_id, private_path, sha256_file, read_json
from . import drift_reports, insights
from .live import live_socket, load_model as load_live_model
from .jobs import Supervisor
from .metrics import RequestMetrics, job_metrics, model_behaviour, reference_uncertain_rate
from .repository import OPEN, Repository
from .schemas import (CLASSES, CreateSession, Login, Page, Patient, Segment, SessionResource, FileResource,
                      Identity as IdentityResource, Capabilities as CapabilitiesResource, ErrorResponse)
from .settings import Settings
from .uploads import receive_source

WEB = Path(__file__).parent / "web"
LOG = logging.getLogger("knee.http")


APP_POLICY = (b"default-src 'self'; script-src 'self'; style-src 'self'; worker-src 'self'; connect-src 'self'; "
              b"object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
# /docs only: Swagger UI is loaded from one pinned CDN version with Subresource Integrity, and its
# start-up script is a same-origin static file, so no inline script is allowed anywhere.
SWAGGER_CDN = "https://cdn.jsdelivr.net/npm/swagger-ui-dist@5.17.14/"
SWAGGER_JS_SRI = "sha384-wmyclcVGX/WhUkdkATwhaK1X1JtiNrr2EoYJ+diV3vj4v6OC5yCeSu+yW13SYJep"
SWAGGER_CSS_SRI = "sha384-wxLW6kwyHktdDGr6Pv1zgm/VGJh99lfUbzSn6HNHBENZlCN7W602k9VkGdxuFvPn"
# Published drift reports (/monitoring/drift/NAME): static pages with inline styles and no scripts at all.
REPORT_POLICY = (b"default-src 'none'; style-src 'unsafe-inline'; img-src data:; base-uri 'none'; form-action 'none'; "
                 b"frame-ancestors 'none'")
DOCS_POLICY = (f"default-src 'self'; script-src 'self' {SWAGGER_CDN}; style-src 'self' {SWAGGER_CDN}; "
               "img-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'none'; "
               "frame-ancestors 'none'").encode()


def route_template(scope):
    route = scope.get("route")
    path = getattr(route, "path", None)
    if path:
        return path
    if scope["path"].startswith("/static/"):
        return "/static/{path}"
    return "unmatched"


class RequestGuard:
    """Bound JSON before model parsing. Leave source streams untouched."""
    def __init__(self, app, settings, metrics):
        self.app, self.settings, self.metrics = app, settings, metrics

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        identifier, started = new_id(), time.monotonic()
        scope.setdefault("state", {})["request_id"] = identifier
        outcome = {"status": 500}
        policy = (DOCS_POLICY if scope["path"] == "/docs" else
                  REPORT_POLICY if scope["path"].startswith("/monitoring/drift/") else APP_POLICY)

        async def secured_send(message):
            if message["type"] == "http.response.start":
                outcome["status"] = message["status"]
                headers = list(message.get("headers", []))
                headers.extend([
                    (b"x-request-id", identifier.encode()), (b"cache-control", b"no-store"),
                    (b"x-content-type-options", b"nosniff"), (b"referrer-policy", b"no-referrer"),
                    (b"content-security-policy", policy),
                    (b"permissions-policy", b"camera=(), microphone=(), geolocation=()"),
                ])
                message["headers"] = headers
            await send(message)
        headers = {k.lower(): v for k, v in scope.get("headers", [])}
        if scope["method"] == "POST":
            data = bytearray()
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return
                data.extend(message.get("body", b""))
                if len(data) > self.settings.max_json_bytes:
                    response = JSONResponse({"error": AppError("JSON_TOO_LARGE", "The JSON request exceeds its limit.", 413).record(identifier)}, 413)
                    return await response(scope, receive, secured_send)
                if not message.get("more_body"):
                    break
            used = False

            async def bounded_receive():
                nonlocal used
                if used:
                    return await receive()
                used = True
                return {"type": "http.request", "body": bytes(data), "more_body": False}
            receive_for_app = bounded_receive
        else:
            receive_for_app = receive
        try:
            await self.app(scope, receive_for_app, secured_send)
        finally:
            # Only the route template is logged (e.g. /v1/sessions/{identifier}); concrete paths,
            # filenames, usernames and query strings are intentionally absent.
            duration = round((time.monotonic() - started) * 1000)
            route = route_template(scope)
            self.metrics.record(scope["method"], route, outcome["status"], duration)
            LOG.info(canonical({"event": "request", "request_id": identifier, "method": scope["method"],
                                "route": route, "status": outcome["status"], "duration_ms": duration}))


DOCS_PAGE = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Knee rehabilitation demo API</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="{SWAGGER_CDN}swagger-ui.css" integrity="{SWAGGER_CSS_SRI}" crossorigin="anonymous">
</head><body><div id="swagger-ui"></div>
<script src="{SWAGGER_CDN}swagger-ui-bundle.js" integrity="{SWAGGER_JS_SRI}" crossorigin="anonymous"></script>
<script src="/static/swagger-init.js"></script>
</body></html>"""


def valid_uuid(value):
    try:
        if str(UUID(value)) != value:
            raise ValueError()
        return value
    except (ValueError, TypeError):
        raise AppError("INVALID_FILTER", "Use a valid resource identifier.", 422)


def parse_limit(query, default, maximum):
    raw = query.get("limit", str(default))
    if not raw.isdecimal() or not 1 <= int(raw) <= maximum:
        raise AppError("INVALID_FILTER", "The page size is outside the supported range.", 422, details={"limit": maximum})
    return int(raw)


def timestamp_filter(value):
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if "T" not in value or parsed.tzinfo is None:
            raise ValueError()
        return parsed.astimezone(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")
    except (ValueError, OverflowError):
        raise AppError("INVALID_FILTER", "Date filters need a valid timestamp with a timezone.", 422)


def query_allowed(request, allowed):
    if set(request.query_params) - set(allowed) or any(len(request.query_params.getlist(k)) != 1 for k in request.query_params):
        raise AppError("INVALID_FILTER", "Unknown or repeated query parameter.", 422)


def create_app(settings=None):
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app):
        os.umask(0o077)
        lock = ServiceLock(settings.data_dir).acquire()
        supervisor = None
        try:
            repo = Repository(settings)
            repo.recover()
            app.state.repo, app.state.generation = repo, new_id()
            app.state.login_lock = asyncio.Lock()
            try:
                bundle = admit_release(settings.release_dir, settings)
                reasons = []
            except Exception:
                bundle, reasons = None, ["MODEL_UNAVAILABLE"]
                try:
                    selected = read_json(Path(__file__).with_name("selected_reference.json"), 262144)
                    if selected.get("schema") == "selected_rf_compatibility_v2" and selected.get("release_compatible") is False:
                        reasons.append("SELECTED_MODEL_CONTRACT_MISMATCH")
                except (OSError, ValueError, TypeError):
                    pass
                LOG.warning(canonical({"event": "analysis_unavailable", "code": "MODEL_UNAVAILABLE"}))
            app.state.bundle, app.state.reasons = bundle, reasons
            app.state.live_model = load_live_model(settings.live_model_path)
            supervisor = Supervisor(repo, settings, app.state.generation, bundle)
            app.state.supervisor = supervisor
            supervisor.start()
            yield
        finally:
            if supervisor:
                supervisor.close()
            lock.close()

    app = FastAPI(title="Knee rehabilitation recording demo", version="15Nov2026_R5", lifespan=lifespan,
                  docs_url=None, redoc_url=None,
                  responses={status: {"model": ErrorResponse} for status in [400,401,403,404,408,409,410,413,415,422,429,500,503]})
    metrics = RequestMetrics()
    app.add_middleware(RequestGuard, settings=settings, metrics=metrics)
    app.state.settings, app.state.metrics = settings, metrics

    def user(request, mutating=False):
        return authenticate(request, app.state.repo, settings, mutating)

    def resource(row, actor):
        return SessionResource.model_validate(app.state.repo.session_resource(row, actor, app.state.bundle is not None)).model_dump()

    @app.exception_handler(AppError)
    async def application_error(request, error):
        headers = {}
        if error.code == "RATE_LIMITED":
            headers["Retry-After"] = str(error.details["limit"])
        elif error.status in (429, 503) and error.retryable:
            headers["Retry-After"] = "5"
        return JSONResponse({"error": error.record(request.state.request_id)}, error.status, headers=headers)

    @app.exception_handler(RequestValidationError)
    async def request_error(request, error):
        code = "INVALID_FILE_DESCRIPTOR" if request.url.path == "/v1/sessions" else "INVALID_REQUEST"
        return JSONResponse({"error": AppError(code, "The request does not match the documented schema.", 422).record(request.state.request_id)}, 422)

    @app.exception_handler(Exception)
    async def internal_error(request, error):
        LOG.error(canonical({"event": "request_failed", "request_id": request.state.request_id, "code": "INTERNAL_ERROR"}))
        return JSONResponse({"error": AppError("INTERNAL_ERROR", "The request could not complete safely.", 500).record(request.state.request_id)}, 500,
                            headers={"X-Request-ID": request.state.request_id, "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})

    @app.get("/health/live", include_in_schema=False)
    async def live():
        return {"status": "up"}

    @app.get("/health/service", include_in_schema=False)
    async def service():
        app.state.repo.one("SELECT 1")
        return {"status": "up"}

    @app.get("/auth/login", response_class=HTMLResponse)
    async def login_page():
        token = issue_challenge(settings)
        response = HTMLResponse((WEB / "login.html").read_text(encoding="utf-8").replace("__LOGIN_CSRF__", html.escape(token, quote=True)))
        response.set_cookie(LOGIN_COOKIE, token, max_age=600, secure=True, httponly=True, samesite="lax", path="/")
        return response

    @app.post("/auth/login", response_model=IdentityResource)
    async def login(request: Request, body: Login):
        validate_login_csrf(request, settings)
        async with app.state.login_lock:
            actor, token = await asyncio.to_thread(verify_credentials, app.state.repo, body, request, settings)
        response = JSONResponse(identity(actor))
        response.set_cookie(SESSION_COOKIE, token, max_age=settings.auth_seconds, secure=True, httponly=True, samesite="lax", path="/")
        response.delete_cookie(LOGIN_COOKIE, secure=True, httponly=True, samesite="lax", path="/")
        return response

    @app.post("/auth/logout")
    async def logout(request: Request):
        actor = user(request, True)
        with app.state.repo.transaction() as connection:
            connection.execute("UPDATE browser_sessions SET revoked=1 WHERE sid=?", (actor["sid"],))
            app.state.repo.audit(connection, "signed_out", actor["id"])
        response = Response(status_code=204)
        response.delete_cookie(SESSION_COOKIE, secure=True, httponly=True, samesite="lax", path="/")
        return response

    @app.get("/v1/me", response_model=IdentityResource)
    async def me(request: Request):
        return identity(user(request))

    @app.get("/v1/capabilities", response_model=CapabilitiesResource)
    async def capabilities(request: Request):
        user(request)
        return settings.capabilities(app.state.bundle, app.state.reasons)

    @app.get("/v1/metrics")
    async def operational_metrics(request: Request):
        """Request volume, latency, error rate, job queue and model state (physiotherapists only)."""
        actor = user(request)
        if actor["role"] != "physiotherapist":
            raise AppError("ACTION_NOT_ALLOWED", "Operational metrics are for physiotherapists.", 403)
        query_allowed(request, [])
        bundle = app.state.bundle
        return {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
                "requests": app.state.metrics.snapshot(),
                "jobs": await asyncio.to_thread(job_metrics, app.state.repo),
                "behaviour": await asyncio.to_thread(model_behaviour, app.state.repo, reference_uncertain_rate(settings.release_dir)),
                "model": {"analysis_ready": bundle is not None and not app.state.reasons,
                          "model_bundle_version": bundle["bundle_id"] if bundle is not None else None,
                          "unavailable_reasons": list(app.state.reasons)}}

    @app.get("/v1/drift")
    async def drift_reports_list(request: Request):
        """Published drift reports, newest first (physiotherapists only). Produced offline by ops/drift_check.py."""
        actor = user(request)
        if actor["role"] != "physiotherapist":
            raise AppError("ACTION_NOT_ALLOWED", "Drift reports are for physiotherapists.", 403)
        query_allowed(request, [])
        reports = await asyncio.to_thread(drift_reports.list_reports, settings.drift_dir)
        return {"available": bool(reports), "reports": reports}

    @app.get("/monitoring/drift/{name}", response_class=HTMLResponse, include_in_schema=False)
    async def drift_report_page(request: Request, name: str):
        try:
            actor = user(request)
        except AppError as error:
            if error.status == 401:
                return RedirectResponse("/auth/login", 303)
            raise
        if actor["role"] != "physiotherapist":
            raise AppError("ACTION_NOT_ALLOWED", "Drift reports are for physiotherapists.", 403)
        content = await asyncio.to_thread(drift_reports.report_html, settings.drift_dir, name)
        if content is None:
            raise AppError("NOT_FOUND", "No drift report with this name.", 404)
        return HTMLResponse(content)

    @app.get("/docs", response_class=HTMLResponse, include_in_schema=False)
    async def api_docs():
        return HTMLResponse(DOCS_PAGE)

    @app.get("/v1/patients", response_model=Page[Patient])
    async def patients(request: Request):
        actor = user(request)
        if actor["role"] != "physiotherapist":
            raise AppError("ACTION_NOT_ALLOWED", "This list is for physiotherapists.", 403)
        query_allowed(request, ["limit", "cursor"])
        query = request.query_params
        limit = parse_limit(query, 20, 100)
        position = cursor_decode(settings, actor, "patients", query.get("cursor"))
        if position is not None and not isinstance(position, str):
            raise AppError("INVALID_FILTER", "Invalid page cursor.", 422)
        rows = app.state.repo.all(
            "SELECT u.id,u.display_name FROM users u JOIN assignments a ON a.patient_id=u.id "
            "WHERE a.therapist_id=? AND u.active=1 AND u.id>? ORDER BY u.id LIMIT ?", (actor["id"], position or "", limit + 1))
        items = rows[:limit]
        return {"items": [{"patient_id": row["id"], "display_name": row["display_name"]} for row in items],
                "next_cursor": cursor_encode(settings, actor, "patients", items[-1]["id"]) if len(rows) > limit else None}

    @app.post("/v1/sessions", status_code=201, response_model=SessionResource)
    async def create_session(request: Request, body: CreateSession):
        actor = user(request, True)
        require_patient(actor)
        key = request.headers.get("idempotency-key", "")
        if not 1 <= len(key) <= 180 or not all(33 <= ord(char) < 127 for char in key):
            raise AppError("INVALID_REQUEST", "Provide an Idempotency-Key for session creation.", 400)
        if body.input_format != "raw_brace_csv_v1":
            raise AppError("INPUT_FORMAT_NOT_ENABLED", "This release accepts original raw Static4ML CSV recordings only.", 422)
        values = body.model_dump()
        fingerprint = digest_json(values)
        # An existing create replay can be reconciled even if a new release is unavailable.
        replay = app.state.repo.one("SELECT fingerprint,session_id FROM replays WHERE user_id=? AND operation='create' AND key=?",
                                    (actor["id"], key))
        if not replay and app.state.bundle is None:
            raise AppError("MODEL_UNAVAILABLE", "An approved model/raw adapter release is required for new analysis.", 503)
        row = app.state.repo.create_session(actor, values, key, fingerprint)
        return JSONResponse(resource(row, actor), 201, headers={"Location": f"/v1/sessions/{row['id']}"})

    @app.get("/v1/sessions", response_model=Page[SessionResource])
    async def history(request: Request):
        actor = user(request)
        app.state.repo.expire()
        query_allowed(request, ["patient_id", "status", "recorded_from", "recorded_to", "limit", "cursor"])
        query = request.query_params
        patient_id = query.get("patient_id") or (actor["id"] if actor["role"] == "patient" else None)
        if not patient_id:
            raise AppError("INVALID_FILTER", "Select an assigned patient.", 422)
        valid_uuid(patient_id)
        app.state.repo.require_patient_access(actor, patient_id)
        where, args = ["patient_id=?"], [patient_id]
        filters = {"patient_id": patient_id}
        if "status" in query:
            if query["status"] not in OPEN + ("ready", "rejected", "failed", "expired"):
                raise AppError("INVALID_FILTER", "Invalid session status.", 422)
            where.append("status=?")
            args.append(query["status"])
            filters["status"] = query["status"]
        for key, operator in [("recorded_from", ">="), ("recorded_to", "<")]:
            if key in query:
                value = timestamp_filter(query[key])
                filters[key] = value
                where.append(f"effective_at{operator}?")
                args.append(value)
        if "recorded_from" in filters and "recorded_to" in filters and filters["recorded_from"] >= filters["recorded_to"]:
            raise AppError("INVALID_FILTER", "The date interval is empty or reversed.", 422)
        limit = parse_limit(query, 20, 100)
        scope = "history:" + digest_json(filters)
        position = cursor_decode(settings, actor, scope, query.get("cursor"))
        if position is not None:
            if type(position) is not list or len(position) != 2 or any(type(x) is not str for x in position):
                raise AppError("INVALID_FILTER", "Invalid history cursor.", 422)
            where.append("(effective_at<? OR (effective_at=? AND id<?))")
            args.extend([position[0], position[0], position[1]])
        rows = app.state.repo.all("SELECT * FROM sessions WHERE " + " AND ".join(where) +
                                 " ORDER BY effective_at DESC,id DESC LIMIT ?", (*args, limit + 1))
        items = rows[:limit]
        return {"items": [resource(row, actor) for row in items],
                "next_cursor": cursor_encode(settings, actor, scope, [items[-1]["effective_at"], items[-1]["id"]]) if len(rows) > limit else None}

    @app.get("/v1/sessions/{identifier}", response_model=SessionResource)
    async def get_session(identifier: str, request: Request):
        actor = user(request)
        app.state.repo.expire()
        return resource(app.state.repo.session(valid_uuid(identifier), actor), actor)

    @app.put("/v1/sessions/{identifier}/source", response_model=SessionResource,
             responses={202: {"model": SessionResource, "description": "Full bytes queued for verification"}},
             openapi_extra={"requestBody": {"required": True, "content": {"application/octet-stream": {"schema": {"type": "string", "format": "binary"}}}}})
    async def upload(identifier: str, request: Request):
        actor = user(request, True)
        require_patient(actor)
        valid_uuid(identifier)
        app.state.repo.session(identifier, actor)
        if any(header in request.headers for header in ["range", "content-range", "upload-offset", "tus-resumable"]):
            raise AppError("INVALID_REQUEST", "Send the complete original file from byte zero.", 400)
        if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/octet-stream":
            raise AppError("UNSUPPORTED_MEDIA_TYPE", "Source PUT requires application/octet-stream.", 415)
        if request.headers.get("content-encoding", "identity").lower() != "identity":
            raise AppError("INVALID_REQUEST", "Upload the untransformed original bytes.", 400)
        row, status = await receive_source(request, app.state.repo, settings, actor, identifier, app.state.generation, app.state.bundle)
        return JSONResponse(resource(row, actor), status, headers={"Location": f"/v1/sessions/{identifier}"})

    @app.get("/v1/sessions/{identifier}/segments", response_model=Page[Segment])
    async def segments(identifier: str, request: Request):
        actor = user(request)
        row = app.state.repo.session(valid_uuid(identifier), actor)
        if row["status"] != "ready":
            raise AppError("RESULTS_NOT_READY", "Results are available only after the session is ready.", 409)
        query_allowed(request, ["side", "exercise", "exercise_status", "segment_kind", "limit", "cursor"])
        query = request.query_params
        filters = {}
        choices = {"side": ["L", "R"], "exercise": CLASSES, "exercise_status": ["predicted", "abstained"],
                   "segment_kind": ["repetition_candidate", "background_window"]}
        for key, values in choices.items():
            if key in query:
                if query[key] not in values:
                    raise AppError("INVALID_FILTER", "Invalid segment filter.", 422)
                filters[key] = query[key]
        if filters.get("exercise_status") == "abstained" and "exercise" in filters:
            raise AppError("INVALID_FILTER", "Uncertain segments have no exercise label.", 422)
        limit = parse_limit(query, 100, 500)
        scope = "segments:" + identifier + ":" + digest_json(filters)
        position = cursor_decode(settings, actor, scope, query.get("cursor"))
        if position is not None and (type(position) is not int or position < 0):
            raise AppError("INVALID_FILTER", "Invalid segment cursor.", 422)
        rows = app.state.repo.all("SELECT payload FROM predictions WHERE session_id=? AND ordinal>? ORDER BY ordinal",
                                 (identifier, position or 0))
        selected = []
        for stored in rows:
            value = json.loads(stored["payload"])
            comparable = {"side": value["side"], "exercise": value["exercise"]["label"],
                          "exercise_status": value["exercise"]["status"], "segment_kind": value["segment_kind"]}
            if all(comparable[key] == expected for key, expected in filters.items()):
                selected.append(value)
                if len(selected) > limit:
                    break
        items = selected[:limit]
        return {"items": items, "next_cursor": cursor_encode(settings, actor, scope, items[-1]["ordinal"]) if len(selected) > limit else None}

    def stored_segments(session_id):
        return [json.loads(stored["payload"]) for stored in app.state.repo.all(
            "SELECT payload FROM predictions WHERE session_id=? ORDER BY ordinal", (session_id,))]

    @app.get("/v1/sessions/{identifier}/insights")
    async def session_insights(identifier: str, request: Request):
        """Plain-language interpretation of one ready session (rule-based; predictions are unchanged)."""
        actor = user(request)
        row = app.state.repo.session(valid_uuid(identifier), actor)
        if row["status"] != "ready":
            raise AppError("RESULTS_NOT_READY", "Results are available only after the session is ready.", 409)
        return insights.session_insights(await asyncio.to_thread(stored_segments, identifier), actor["role"])

    @app.get("/v1/patients/{patient_id}/progress")
    async def patient_progress(patient_id: str, request: Request):
        """Trend points for the patient's ready sessions, oldest first (latest 52)."""
        actor = user(request)
        valid_uuid(patient_id)
        app.state.repo.require_patient_access(actor, patient_id)
        rows = app.state.repo.all("SELECT * FROM sessions WHERE patient_id=? AND status='ready' "
                                 "ORDER BY effective_at DESC,id DESC LIMIT 52", (patient_id,))
        sessions = [(resource(row, actor), await asyncio.to_thread(stored_segments, row["id"])) for row in reversed(rows)]
        return insights.progress(sessions)

    @app.get("/v1/files/{identifier}", response_model=FileResource)
    async def file_metadata(identifier: str, request: Request):
        return app.state.repo.file_resource(app.state.repo.file(valid_uuid(identifier), user(request)))

    @app.get("/v1/files/{identifier}/content", response_class=Response,
             responses={200: {"content": {"text/csv": {"schema": {"type": "string", "format": "binary"}}}}})
    async def file_content(identifier: str, request: Request):
        row = app.state.repo.file(valid_uuid(identifier), user(request))
        if "range" in request.headers:
            raise AppError("INVALID_REQUEST", "Download and verify the complete result file.", 400)
        path = private_path(settings.data_dir / "results", row["path"])
        if not path.exists() or path.stat().st_size != row["size_bytes"] or sha256_file(path) != row["sha256"]:
            raise AppError("STORAGE_ERROR", "The stored result failed its integrity check. Contact the operator.", 500)
        return FileResponse(path, media_type="text/csv; charset=utf-8", filename="results.csv",
                            headers={"Content-Length": str(row["size_bytes"]), "Content-Encoding": "identity"})

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    @app.get("/sessions/{identifier}", response_class=HTMLResponse, include_in_schema=False)
    @app.get("/patients/{patient_id}", response_class=HTMLResponse, include_in_schema=False)
    @app.get("/monitoring", response_class=HTMLResponse, include_in_schema=False)
    @app.get("/drift-scenarios", response_class=HTMLResponse, include_in_schema=False)
    async def application_page(request: Request, identifier: str | None = None, patient_id: str | None = None):
        try:
            actor = user(request)
            if identifier:
                app.state.repo.session(valid_uuid(identifier), actor)
            if patient_id:
                app.state.repo.require_patient_access(actor, valid_uuid(patient_id))
        except AppError as error:
            if error.status == 401:
                return RedirectResponse("/auth/login", 303)
            raise
        return HTMLResponse((WEB / "app.html").read_text(encoding="utf-8"))

    @app.get("/live", response_class=HTMLResponse, include_in_schema=False)
    async def live_page(request: Request):
        try:
            user(request)
        except AppError as error:
            if error.status == 401:
                return RedirectResponse("/auth/login", 303)
            raise
        return HTMLResponse((WEB / "live.html").read_text(encoding="utf-8"))

    @app.websocket("/v1/live")
    async def live_guess(websocket: WebSocket):
        """Live exercise guess from a knee brace stream (see knee_demo/live.py)."""
        await live_socket(websocket, app)

    app.mount("/static", StaticFiles(directory=WEB), name="static")
    from .api_docs import decorate_openapi
    decorate_openapi(app)
    return app


def main():
    import uvicorn
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    uvicorn.run(create_app(), host="127.0.0.1", port=8000, workers=1, access_log=False,
                proxy_headers=True, forwarded_allow_ips="127.0.0.1,::1", ws_max_size=65_536)


if __name__ == "__main__":
    main()

