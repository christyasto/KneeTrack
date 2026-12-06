# Local operations

## Settings and exposure

The app uses KNEE_DATA_DIR, KNEE_RELEASE_DIR, KNEE_SECRET_FILE, KNEE_ORIGIN and optional KNEE_DATA_CAP_BYTES. A generated secret is required; there are no shipped production passwords.

setup.ps1/setup.sh create the local secret, site certificate and public rootCA copy and write .env. They call mkcert -install, which may need an OS trust prompt.

The app listens on loopback port 8000. Caddy shares its network namespace in Compose and exposes HTTPS on 8443. Only loopback proxy headers are trusted by Uvicorn. Caddy's default forwarding behaviour removes untrusted incoming forwarded-header values. The app does not accept arbitrary X-Forwarded-For on its own.

Compose publishes 8443 on loopback unless setup explicitly uses -Lan/--lan. For a phone, choose a LAN-reachable hostname/IP, match it in KNEE_ORIGIN and the certificate, restrict the host firewall to the intended LAN, and install/trust the public rootCA certificate on that device. Never copy rootCA-key.pem. A certificate-warning bypass does not qualify a device.

The proxy permits the advertised 20 MiB body and a slightly larger timeout envelope than the application's 60/600-second transfer limits. Downloads are not dynamically compressed. Actual proxy throughput and timeout behaviour still require a deployed-path smoke test.

## Accounts and assignments

With Compose running:

~~~sh
docker compose exec app python -m knee_demo.operator provision --username demo_patient --role patient --display-name "Demo patient"
docker compose exec app python -m knee_demo.operator provision --username demo_therapist --role physiotherapist --display-name "Demo physiotherapist"
docker compose exec app python -m knee_demo.operator assign --patient PATIENT_UUID --therapist THERAPIST_UUID
docker compose exec app python -m knee_demo.operator status
~~~

Replace UUID placeholders with returned IDs. Passwords are entered privately and hashed with Argon2. Re-provisioning the same username/role resets its password and revokes its browser sessions. Assignment revocation takes effect on subsequent requests:

~~~sh
docker compose exec app python -m knee_demo.operator assign --patient PATIENT_UUID --therapist THERAPIST_UUID --revoke
~~~

The status command is an operator console and includes account labels. Do not publish its output.

## Model release

Use docs/model-handoff.md. Install a fresh, externally approved release while the application is stopped. Keep the previous code/image/release together with a verified data snapshot for rollback. Do not change release files while a job is running.

A production release needs actual fitted four-class forests, healthy-only peak target provenance, validated acquisition/calibration/segmentation/decision evidence and full raw-to-both-head parity. A three-class legacy pickle, missing regressor, unavailable raw adapter or failed smoke blocks new analysis.

A normal service with an unavailable model can still serve authorised history. The /health/service check reports core service access, while /v1/capabilities reports analysis readiness.

## Start, stop and tests

PowerShell:

~~~powershell
.\scripts\run.ps1 -Action Start
.\scripts\run.ps1 -Action Status
.\scripts\run.ps1 -Action Stop
.\scripts\run.ps1 -Action Test
~~~

macOS:

~~~sh
sh scripts/run.sh start
sh scripts/run.sh status
sh scripts/run.sh stop
sh scripts/run.sh test
~~~

Start recreates the app/proxy together. Stop retains volumes. Never use volume removal as an ordinary restart. There must be one app process/replica; the OS-held data-directory lock also refuses accidental overlap.

Shutdown/restart can fail active uploads/jobs explicitly. Ready results persist. There is no automatic replay. If a crash leaves active states and the service is stopped, the guarded recover command marks them interrupted before maintenance:

~~~sh
docker compose run --rm --no-deps app python -m knee_demo.operator recover
~~~

## Reset abandoned drafts

Stop the service first so no writer can be active. Select explicit IDs:

~~~sh
docker compose run --rm --no-deps app python -m knee_demo.operator reset --session-id SESSION_UUID
docker compose run --rm --no-deps app python -m knee_demo.operator reset --session-id SESSION_UUID --apply
~~~

The first command is a dry run. Reset only accepts draft/clean upload_failed sessions without a complete source. It refuses ready/full-upload data and uncertain quarantined staging. It records the affected IDs/count and expires those drafts. There is no web reset route.

## Retention and capacity

The 1 GiB private-data cap is an admission safeguard. It accounts conservatively for incoming sources, result/candidate copies and outstanding reservations. DB/log margin is separate. On insufficient capacity, preserve data and refuse new work. A verified archive copy does not reclaim local capacity.

No complete source/result, complete rejected upload, retained backup or archive is automatically purged. Incomplete staging is removed safely after failure or unfinished expiry. A complete upload that failed later remains private for manual inspection.

## Archive and restore

The CLI was tested on a stopped local data directory, including a ready session, complete source, byte-for-byte archive verification and a restored result. Container/host-mounted archive destinations remain a deployment check.

The command copies the complete stopped application data plus its release to a new destination. It rejects an overlapping/existing destination, active service lock, active work, symlinks and incomplete staging. It writes an archive manifest with scope, sizes, hashes, operator and time, then reopens the archived database and verifies linked ready results. Copy/readback failure leaves local originals untouched.

Choose a private destination parent first. On Windows, set appropriate owner-only ACLs on that parent before copying; Python file copying does not reproduce Windows ACLs. The archive leaf is owner-only on Unix. Protect secrets separately; the signing key and local CA key are not part of the data snapshot.

For a local Python deployment, with KNEE_DATA_DIR/KNEE_RELEASE_DIR/KNEE_SECRET_FILE set to its actual paths:

~~~sh
python -m knee_demo.operator archive --destination NEW_ARCHIVE_DIRECTORY --operator REVIEWER
python -m knee_demo.operator archive --destination NEW_ARCHIVE_DIRECTORY --operator REVIEWER --apply
python -m knee_demo.operator verify-archive --archive NEW_ARCHIVE_DIRECTORY
python -m knee_demo.operator restore --archive NEW_ARCHIVE_DIRECTORY --destination NEW_DATA_DIRECTORY
python -m knee_demo.operator restore --archive NEW_ARCHIVE_DIRECTORY --destination NEW_DATA_DIRECTORY --apply
~~~

Replace the paths with new absolute destinations. Restore never overwrites an existing directory or deletes the archive. Verify the result, then point a stopped matching application at the restored data directory and matching release. Preserve the old directory until the replacement has been checked.

For Compose, bind a chosen private host archive parent into the one-off maintenance container, for example:

~~~powershell
$archiveParent = (Resolve-Path ".\archives").Path
docker compose stop
docker compose run --rm --no-deps --volume ($archiveParent + ":/archives") app python -m knee_demo.operator archive --destination /archives/knee-snapshot --operator REVIEWER
docker compose run --rm --no-deps --volume ($archiveParent + ":/archives") app python -m knee_demo.operator archive --destination /archives/knee-snapshot --operator REVIEWER --apply
~~~

Create/protect archives before resolving it. Verify the mounted destination's ownership for UID 10001. This example is not a successful container-run claim. Restore to a fresh data directory/volume and use an explicit deployment override to mount that restored directory at /data. Check ownership and matching release before starting; do not overwrite the old volume in place.

Rollback follows the same stopped-service procedure: restore a verified data snapshot to a new location, select the corresponding code/image/schema/model/config, run admission, and compare a stored ready-result hash. Never downgrade an in-use SQLite database blindly.

## Evidence to collect before claiming support

Run both-head parity with the actual approved artifact, then the deployed proxy upload/download/restart checks. Record image/source/bundle/config/runtime identities and measured memory/latency. Repeat on Windows/macOS architectures being claimed and physical Chrome on iOS/Android. Record OS/browser versions, network interruption, screen lock/background, hash verification and certificate trust. Emulation and an untrusted temporary test certificate do not replace those checks.

## Primary references

- [FastAPI JWT/password primitives](https://fastapi.tiangolo.com/tutorial/security/oauth2-jwt/)
- [Python pickle trust boundary](https://docs.python.org/3/library/pickle.html)
- [Caddy reverse proxy and forwarded headers](https://caddyserver.com/docs/caddyfile/directives/reverse_proxy)
- [Caddy timeout options](https://caddyserver.com/docs/caddyfile/options)
- [Caddy request-body limit](https://caddyserver.com/docs/caddyfile/directives/request_body)
- [mkcert certificate/trust workflow](https://github.com/FiloSottile/mkcert)

