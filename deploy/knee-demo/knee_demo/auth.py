"""Provisioned passwords, fixed-algorithm JWT cookies and current DB access."""
import hashlib
import hmac
import secrets
import time
from urllib.parse import urlsplit

import jwt
from pwdlib import PasswordHash

from .common import AppError, new_id

PASSWORDS = PasswordHash.recommended()
DUMMY_HASH = PASSWORDS.hash(secrets.token_urlsafe(32))
SESSION_COOKIE = "__Host-knee_session"
LOGIN_COOKIE = "__Host-login_csrf"


def same_origin(request, settings):
    origin = request.headers.get("origin")
    if not origin:
        referer = request.headers.get("referer")
        if referer:
            parsed = urlsplit(referer)
            origin = f"{parsed.scheme}://{parsed.netloc}"
    if origin != settings.origin:
        raise AppError("CSRF_FAILED", "Refresh this page and submit from the configured application origin.", 403)


def issue_challenge(settings):
    now = int(time.time())
    return jwt.encode({"iss": settings.issuer, "aud": "knee-login-csrf", "iat": now, "exp": now + 600,
                       "nonce": secrets.token_urlsafe(32)}, settings.signing_secret, algorithm="HS256")


def validate_login_csrf(request, settings):
    same_origin(request, settings)
    cookie, header = request.cookies.get(LOGIN_COOKIE), request.headers.get("x-csrf-token")
    if not cookie or not header or not hmac.compare_digest(cookie, header):
        raise AppError("CSRF_FAILED", "Refresh the sign-in page before trying again.", 403)
    try:
        claims = jwt.decode(cookie, settings.signing_secret, algorithms=["HS256"],
                            issuer=settings.issuer, audience="knee-login-csrf",
                            options={"require": ["iss", "aud", "iat", "exp", "nonce"]})
        if any(type(claims[k]) is not int for k in ("iat", "exp")) or claims["exp"] - claims["iat"] != 600:
            raise ValueError()
    except (jwt.PyJWTError, ValueError):
        raise AppError("CSRF_FAILED", "The sign-in challenge has expired. Refresh the sign-in page.", 403)


def authentication_required():
    return AppError("AUTHENTICATION_REQUIRED", "Sign in, then retrieve the current session status.", 401)


def authenticate(request, repo, settings, mutating=False):
    token = request.cookies.get(SESSION_COOKIE)
    try:
        if not token:
            raise ValueError()
        claims = jwt.decode(token, settings.signing_secret, algorithms=["HS256"],
                            issuer=settings.issuer, audience=settings.audience,
                            options={"require": ["iss", "aud", "sub", "sid", "iat", "exp"]})
        if any(type(claims[k]) is not int for k in ("iat", "exp")):
            raise ValueError()
        now = time.time()
        if claims["iat"] > now + 5 or claims["exp"] - claims["iat"] != settings.auth_seconds:
            raise ValueError()
        record = repo.one("SELECT * FROM browser_sessions WHERE sid=?", (claims["sid"],))
        if (not record or record["revoked"] or record["user_id"] != claims["sub"] or record["expires"] <= now or
                now - record["last_seen"] > settings.auth_idle_seconds):
            raise ValueError()
        user = repo.user(claims["sub"])
        if not user:
            raise ValueError()
    except (jwt.PyJWTError, ValueError, KeyError, TypeError):
        raise authentication_required()
    if mutating:
        same_origin(request, settings)
        supplied = request.headers.get("x-csrf-token", "")
        if not supplied or not hmac.compare_digest(supplied, record["csrf"]):
            raise AppError("CSRF_FAILED", "Refresh your identity before submitting another action.", 403)
    with repo.transaction() as connection:
        connection.execute("UPDATE browser_sessions SET last_seen=? WHERE sid=? AND revoked=0", (now, record["sid"]))
    user["sid"], user["csrf"] = record["sid"], record["csrf"]
    return user


def identity(user):
    return {"user_id": user["id"], "role": user["role"],
            "patient_id": user["id"] if user["role"] == "patient" else None,
            "display_name": user["display_name"], "csrf_token": user["csrf"]}


def require_patient(user):
    if user["role"] != "patient":
        raise AppError("ACTION_NOT_ALLOWED", "Only a patient can submit a recording.", 403)


def login_keys(username, request, settings):
    ip = request.client.host if request.client else "unknown"
    # Trust only the socket peer. Never accept arbitrary X-Forwarded-For.
    return ["account:" + hmac.new(settings.signing_secret.encode(), username.casefold().encode(), hashlib.sha256).hexdigest(),
            "ip:" + hmac.new(settings.signing_secret.encode(), ip.encode(), hashlib.sha256).hexdigest()]


def throttle_check(repo, keys):
    now = time.time()
    with repo.transaction() as connection:
        connection.execute("DELETE FROM login_failures WHERE occurred<=?", (now - 900,))
        for key in keys:
            attempts = connection.execute("SELECT occurred FROM login_failures WHERE key=? ORDER BY occurred", (key,)).fetchall()
            if len(attempts) >= 5:
                wait = max(1, int(901 - (now - attempts[0]["occurred"])))
                raise AppError("RATE_LIMITED", "Too many failed sign-in attempts. Try again after the stated wait.", 429, True,
                               {"limit": wait})


def verify_credentials(repo, body, request, settings):
    keys = login_keys(body.username, request, settings)
    throttle_check(repo, keys)
    user = repo.one("SELECT * FROM users WHERE username=?", (body.username,))
    password_hash = user["password_hash"] if user else DUMMY_HASH
    try:
        correct = PASSWORDS.verify(body.password, password_hash)
    except Exception:
        correct = False
    if not user or not user["active"] or not correct:
        with repo.transaction() as connection:
            for key in keys:
                connection.execute("INSERT INTO login_failures VALUES(?,?)", (key, time.time()))
            # A fixed-size bound prevents username/IP churn growing the counter table.
            connection.execute("DELETE FROM login_failures WHERE rowid IN "
                               "(SELECT rowid FROM login_failures ORDER BY occurred DESC LIMIT -1 OFFSET ?)", (20480,))
        raise AppError("AUTHENTICATION_REQUIRED", "The username or password is invalid.", 401)
    now, sid, csrf = time.time(), new_id(), secrets.token_urlsafe(32)
    with repo.transaction() as connection:
        connection.execute("INSERT INTO browser_sessions VALUES(?,?,?,?,?,?,0)",
                           (sid, user["id"], csrf, now, now, now + settings.auth_seconds))
        connection.execute("DELETE FROM login_failures WHERE key=?", (keys[0],))
        repo.audit(connection, "signed_in", user["id"])
    token = jwt.encode({"iss": settings.issuer, "aud": settings.audience, "sub": user["id"], "sid": sid,
                        "iat": int(now), "exp": int(now) + settings.auth_seconds},
                       settings.signing_secret, algorithm="HS256")
    user.update(sid=sid, csrf=csrf)
    return user, token


def cursor_encode(settings, user, scope, position):
    now = int(time.time())
    return jwt.encode({"iss": settings.issuer, "aud": "knee-cursor", "iat": now, "exp": now + 3600,
                       "sub": user["id"], "scope": scope, "position": position},
                      settings.signing_secret, algorithm="HS256")


def cursor_decode(settings, user, scope, token):
    if not token:
        return None
    if len(token) > 4096:
        raise AppError("INVALID_FILTER", "Invalid page cursor.", 422)
    try:
        claims = jwt.decode(token, settings.signing_secret, algorithms=["HS256"],
                            issuer=settings.issuer, audience="knee-cursor",
                            options={"require": ["iss", "aud", "iat", "exp", "sub", "scope", "position"]})
        if claims["sub"] != user["id"] or claims["scope"] != scope:
            raise ValueError()
        return claims["position"]
    except (jwt.PyJWTError, ValueError, TypeError):
        raise AppError("INVALID_FILTER", "This cursor does not belong to this account and query.", 422)

