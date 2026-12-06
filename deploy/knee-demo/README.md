# Knee rehabilitation recording demo

A FastAPI web app for uploading knee-brace CSV recordings, reviewing results and downloading verified reports. The Docker Desktop deployment provides HTTPS, a single application worker and persistent SQLite storage. It defaults to `https://localhost:8443` on the Docker host.

## Deploy with Docker Desktop

Clone the repository and open the `deploy/knee-demo` folder containing `Dockerfile` and `compose.yaml`. The first build needs internet access to Docker Hub and PyPI. Docker Desktop includes Compose. Python runs inside the app image.

### Windows 11 with WSL 2

1. Enable hardware virtualization in firmware if Task Manager shows it is disabled. If WSL is absent, run `wsl --install` in Administrator PowerShell and restart when prompted. Run `wsl --update` and `wsl --version`.
2. Install Docker Desktop using the WSL 2 backend and start it in Linux-container mode. Download the `mkcert` executable for your architecture from its official releases, rename it to `mkcert.exe` and put its folder on your user PATH. Open a new PowerShell window.
3. From `deploy/knee-demo`, run the following. Approve the OS trust prompt for the local HTTPS certificate authority when prompted.

~~~powershell
docker version
docker compose version
docker info --format '{{.OSType}}'
mkcert -version
Get-ChildItem .\scripts\*.ps1 | Unblock-File
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\scripts\setup.ps1
.\scripts\run.ps1 -Action Start
~~~

The execution policy applies only to this PowerShell session. Review downloaded scripts before unblocking them. The Docker version output should include a Server section and the OS check should show `linux`.

### macOS

1. Install and start Docker Desktop for your Mac's processor. Install `mkcert` from its official releases or run `brew install mkcert` if you have Homebrew. Docker Desktop and `mkcert` must be on your terminal's PATH.
2. From `deploy/knee-demo`, run the following. Approve the Keychain trust prompt when requested. Allow Docker to share the project folder if prompted.

~~~sh
docker version
docker compose version
docker info --format '{{.OSType}}'
mkcert -version
openssl version
sh scripts/setup.sh
sh scripts/run.sh start
~~~

The setup scripts create `.env`, a random signing key and local HTTPS files, then build the app image. Keep the generated files private, including the `mkcert` CA private key. The signing key is reused on subsequent setup runs.

Official setup references, checked 2026-11-18. [Docker Desktop for Windows](https://docs.docker.com/desktop/setup/install/windows-install/), [Docker Desktop for Mac](https://docs.docker.com/desktop/setup/install/mac-install/), [Microsoft WSL](https://learn.microsoft.com/en-us/windows/wsl/install), [mkcert](https://github.com/FiloSottile/mkcert#installation), [mkcert releases](https://github.com/FiloSottile/mkcert/releases).

## Verify and sign in

~~~sh
docker compose ps
docker compose logs --tail=100 app tls
~~~

Wait for `app` to be healthy and `tls` to be running. In a browser on the Docker host, open `https://localhost:8443/health/service` and check for `{"status":"up"}`. Then open `https://localhost:8443`. If the browser was open during setup, restart it before checking certificate trust.

Provision two demo users. The CLI prompts for passwords interactively.

~~~sh
docker compose exec app python -m knee_demo.operator provision --username demo_patient --role patient --display-name "Demo patient"
docker compose exec app python -m knee_demo.operator provision --username demo_therapist --role physiotherapist --display-name "Demo physiotherapist"
docker compose exec app python -m knee_demo.operator assign --patient PATIENT_UUID --therapist THERAPIST_UUID
~~~

Replace the UUID placeholders with IDs returned by provisioning. Use separate browser sessions for the two accounts. The patient can view their own sessions. The physiotherapist can view sessions for assigned patients. Re-provisioning a username resets its password and revokes its existing browser sessions.

## Run analysis

The approved model release `synthetic-v2-3-rf-20261125-967015f5f8` is committed in `release/` (built by `knee-rehab-ml/scripts/build_app_model.py`; results in `knee-rehab-ml/docs/APP_MODEL.md`), so analysis is available straight after setup. Check that the UI indicates analysis is available, or that the signed-in `/v1/capabilities` endpoint reports `analysis_ready: true`.

Sign in as the demo patient and upload `release/fixtures/V23B10001.csv` (simulated healthy session) or `release/fixtures/V23S10001.csv` (simulated severe session). The full demo set of 30 held-out test recordings, with an answer key and the expected results, is written by the build to `knee-rehab-ml/build/app_model/demo/recordings/`. The small synthetic CSV bundled in `knee_demo/web/` is sampled at 4 Hz for the app's tests and does not match the release's input profile (about 100 Hz with a 1 s initial rest): the real release rejects it.

To install a rebuilt release, stop Compose, replace the contents of `release/` with the new release, verify and approve it as in the [model handoff](docs/model-handoff.md), and make its files readable by the application container (UID 10001). The release needs both model files plus the referenced fixtures, reviewed evidence, parity report and approval for the matching code and runtime. Start Compose again and check `analysis_ready`.

The backend test image exercises the analysis workflow with synthetic inputs and handwritten forests independently of a trained release.

~~~powershell
.\scripts\run.ps1 -Action Test
~~~

~~~sh
sh scripts/run.sh test
~~~

## Live brace (Bluetooth)

The **Live brace** page (`/live`, in the menu for both roles) connects to the two knee boards over Web Bluetooth and shows one running exercise guess for the person every 0.1 s. The browser decodes the boards' packets and sends them over a WebSocket (`/v1/live`, sign-in and same origin required) to a separate, optional two-knee model (all 6 sensors) that the server runs. Without that model the page says so and the rest of the app works as before.

1. Build the model in `knee-rehab-ml`: `python scripts\run_live_real.py`. It is trained on real brace recordings, which are not committed, and is personalised to the presenter on purpose: the live demo is a proof of concept that the brace, Bluetooth and the model work together in real time, not a measure of accuracy on new people. The scores for a new person and for the presenter are in [`knee-rehab-ml/docs/LIVE_REAL_MODEL.md`](../../knee-rehab-ml/docs/LIVE_REAL_MODEL.md). Without the recordings, `python scripts\run_live_both.py` builds the simulation-only model in `build/live_both/` instead.
2. Copy `knee-rehab-ml/build/live_real/live_both_model.npz` to `deploy/knee-demo/local/live/` (Compose mounts that folder read-only at `/live`).
3. Rebuild and restart: `docker build --target production -t knee-demo:local .` then `.\scripts\run.ps1 -Action Start`.
4. In Chrome or Edge, open `https://localhost:8443/live`, press **Connect board** on each knee's card, keep both legs straight and still, press **Start**.

No board? **Replay a recording** sends a saved brace CSV with both knees at real speed through the same socket: use `knee-rehab-ml/build/live_both/replay_both_knees_*.csv` (a held-out test session with the knees in step). The fixtures in `release/fixtures/` move the two legs on separate timelines, so the two-knee model gives odd answers on them. Wiring, decoding, checks and troubleshooting: [`knee-rehab-ml/docs/LIVE_DEMO_SETUP.md`](../../knee-rehab-ml/docs/LIVE_DEMO_SETUP.md). The live guess has no severity or bend angle; those still come from an upload.

## Stop, restart and troubleshoot

~~~sh
docker compose stop
docker compose up -d --force-recreate
~~~

The named `knee-data` volume stores accounts, recordings and results across restarts. Avoid `docker compose down -v` unless you intend to delete that state. See the [operations guide](docs/runbook.md) for backup and recovery.

| Symptom | What to check |
| --- | --- |
| Engine unavailable | Launch Docker Desktop and wait for its Linux server. |
| Port 8443 already in use | Free it before startup. |
| HTTPS trust failure | Check `mkcert -install`, the hostname and whether the browser needs to restart. |
| App unhealthy or proxy exits | Inspect `docker compose logs --tail=100 app tls`. Check that Docker can read the mounted files created by setup. |
| Analysis unavailable | Check the model release and its evidence, approval, code hashes and Python/NumPy runtime. |
| Therapist has no sessions | Check the assignment and whether the patient has submitted a recording. |

## Source layout

| Path | Contents |
| --- | --- |
| `knee_demo/` | API, browser UI, worker, inference and operator commands. The bundled CSV is synthetic. Browser recording times use UTC. |
| `Dockerfile`, `compose.yaml`, `deploy/Caddyfile` | Linux application image, Compose services and HTTPS proxy. |
| `scripts/` | Windows and macOS setup and launch scripts, plus contract export. |
| `docs/` | Model handoff, export schemas and local operations. |
| `tests/` | Synthetic backend and optional Chromium browser tests. |
| `release/` | The approved model release (two plain-data model files, evidence, parity fixtures, approval record). |

Keep generated keys, certificates, `.env`, archives, databases and participant recordings outside public commits. The committed release is trained on simulated data only. The live demo model is built locally from real recordings and is not committed. Before publishing, confirm the source redistribution terms and choose a license if you have authority to grant one. Deploy on localhost for the demo. Public hosting requires a separate deployment configuration.

CI checks the Compose file, builds the test and production images, runs the backend tests in the image and runs the end-to-end smoke test. Inference with the committed release is checked by its parity fixtures at every start-up (`knee_demo.bundle.admit_release`).
