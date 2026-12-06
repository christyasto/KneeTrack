# Operations checks: smoke test, model-approval lock, load test, drift check, live metrics

Five checks that show the app works end to end, cannot silently lose its approved model, behaves correctly under load, notices when new data drift away from the data it was tested on, and reports its health while running.

Run every command from `deploy/knee-demo`. None of these files are in the app image.

```sh
python -m pip install -r requirements-test.txt -r ops/requirements-ops.txt
```

## 1. Smoke test: does the whole journey work?

`ops/smoke_test.py` signs in, uploads a CSV, waits for the analysis, lists the segments, downloads the result CSV and checks its SHA-256, then signs out. It prints the time for each step and exits with 1 on any failure.

| Use | Command |
|---|---|
| Built-in test server (test model, synthetic data). **CI runs this on every change** | `python ops/smoke_test.py --start-fixture` |
| A running deployment, e.g. local Compose | `SMOKE_PASSWORD=... python ops/smoke_test.py --base-url https://localhost:8443 --username demo_patient` |
| A deployment without an approved model yet (checks sign-in and health only) | add `--allow-no-model` |

`--start-fixture` needs `openssl` on the PATH to make a temporary certificate. It is included with Git for Windows and with macOS/Linux.

Expected output (test server, 24 Nov 2026):

```
[PASS] service health (32 ms)
[PASS] sign in (99 ms)
[PASS] model ready (12 ms)
[PASS] create session (17 ms)
[PASS] upload CSV (21 ms)
[PASS] analysis finished (1055 ms)
[PASS] segments listed (14 ms)
[PASS] result download verified (74 ms)
[PASS] sign out (35 ms)
SMOKE TEST PASSED: 9 steps in 1.4 s
```

## 2. Model-approval lock: can a change silently switch analysis off?

The app only admits a model release whose recorded hashes of `knee_demo/{schemas,raw,forest,bundle,exports}.py` and Python/NumPy versions match the running image exactly. If they don't, the app still starts, but analysis is quietly disabled.

- `release-lock.json` records the expected values.
- CI builds the image, prints its actual values, and runs `ops/check_release_lock.py`.
- A pull request that changes those files or the runtime **fails CI**. The failure explains the three steps needed if the change is intended:
  1. update the lock;
  2. re-export and re-approve the model;
  3. rebuild the release with `knee-rehab-ml/scripts/build_app_model.py`.

When a model release is approved, record its `bundle_id` in `approved_release` in the lock.

## 3. Load test: how does it behave with several users?

The app is designed to run **one analysis at a time**, with up to 9 uploads/jobs waiting and up to 3 open sessions per patient (`knee_demo/settings.py`). Hundreds of simulated uploaders would only measure the "busy" answer, so `ops/locustfile.py` uses three realistic user types:

| User type | Weight | What it does |
|---|---|---|
| Browsing patient | 3 | History, session detail, segments, capabilities |
| Browsing physiotherapist | 1 | Assigned patients and their histories |
| Uploading patient | 1 | Upload the synthetic CSV and wait for the result |

Each user signs in once. 503 `SERVICE_BUSY` and 429 `OPEN_SESSION_LIMIT` are the app's designed back-pressure; they appear as `BUSY` rows, not failures. Each analysis appears as a `JOB` row with its total time.

### Start a target

Built-in test server (example with port 9443):

```sh
openssl req -x509 -newkey rsa:2048 -nodes -days 1 -subj "/CN=localhost" -keyout key.pem -out cert.pem
python -m tests.fixture_server --root ./lt-state --cert cert.pem --key key.pem --port 9443
```

(In Git Bash, prefix the openssl command with `MSYS_NO_PATHCONV=1`.)

For local Compose with the real model, use `--host https://localhost:8443`. Set `LOADTEST_PATIENTS`, `LOADTEST_PHYSIOS` and `LOADTEST_PASSWORD` to **synthetic test accounts only**, on a data volume you can throw away.

### Scenarios and pass criteria

| Scenario | Command (add `--host ...`) | Pass criteria |
|---|---|---|
| S1 Everyday use | `locust -f ops/locustfile.py BrowsingPatient BrowsingPhysio --headless -u 20 -r 2 -t 5m --csv results/s1` | 0 % failures; p50 < 100 ms and p95 < 300 ms for every `GET` |
| S2 Analysis queue | `locust -f ops/locustfile.py UploadingPatient --headless -u 12 -r 4 -t 5m --csv results/s2` | No failures (500s). Extra uploads get `BUSY` answers, not errors. Every accepted analysis ends `ready`. `JOB` p95 ≤ 60 s (the job limit) |
| S3 Soak | `locust -f ops/locustfile.py --headless -u 4 -r 1 -t 30m --csv results/s3` | 0 % failures. App memory (`docker stats`) grows < 20 %. No storage errors |

Record the CSV files and a screenshot of the Locust charts for the report. Do not commit result files: `*.csv` is gitignored.

### Example: 45-second check against the test server (24 Nov 2026, Windows laptop)

8 users (mixed types), 276 requests, **0 failures**:

- every-day `GET` p95: 25–67 ms;
- sign-in p50: 240 ms (Argon2 password hashing, by design);
- 10 analyses `ready`, each about 1.05 s with the test model.

This is a functional check, not the formal S1–S3 run, which should use the real approved model on the demo machine.

## 4. Drift check: does new data still look like the reference?

`ops/drift_check.py` compares a **reference** set of raw brace recordings (data the model did **not** train on, such as held-out recordings; training recordings make clean data look drifted because the model is overconfident on them) with a **current** set (recent uploads, or simulated drift files). Both sets run through the app's own parsing, feature and model code, so it sees exactly what the deployed model sees. NumPy only (no SciPy or Evidently).

The answer is one verdict: **Stable** (nothing changed), **Changing** (small changes, keep watching) or **Drift Detected** (a change that matters: act), built from six checks:

| # | Check | Measure | Changing | Drift Detected |
|---|---|---|---|---|
| 1 | The 22 features, one at a time | PSI (population stability index) and KS distance D; shuffle test, corrected for 22 features | real change with PSI ≥ 0.1 | real change with PSI ≥ 0.25 |
| 2 | All features together | Can a logistic regression (our NumPy code) tell old from new? AUC on recordings it did not train on | AUC ≥ 0.6 | AUC ≥ 0.75 |
| 3 | Predicted exercise mix | Chi-square statistic; shuffle test | real change | never (a new programme can be genuine) |
| 4 | "Uncertain" answers | Share of segments the model declined; shuffle test (rise only) | real rise | real rise of ≥ 5 points |
| 5 | Sensor health | **Creep**: slope of each sensor's resting baseline during a recording (% of rest level per minute); also rest noise and rest level | real change ≥ 0.5 %/min | real change ≥ 2 %/min |
| 6 | Rejected uploads | Share of files the app refused, by reason | rise ≥ 10 points | rise ≥ 25 points |

**How "real" is decided: shuffle whole recordings.** Each test asks how often chance alone gives a difference this big if we randomly reshuffle which recordings count as reference and which as current (every possible split when there are few recordings, otherwise 1,999 random shuffles; seeded). Whole recordings are shuffled, never single segments: segments cut from one recording share its rest calibration, so they are not independent, and segment-level tests (the earlier KS + Bonferroni version) raised false alarms on clean data. For the 22 features, each shuffle keeps the largest D over all features (Westfall-Young), so the 22 tests together keep a 5 % false-alarm rate. A real difference only raises an alert when it is also large enough to matter. The thresholds are fixed in the code (`PSI_*`, `AUC_*`, `CREEP_*`, ...) and were set before running any scenario.

Each set needs at least 5 recordings and 20 segments; below that the verdict is **Not enough data**. Exit code: 0 = Stable or Changing, 1 = Drift Detected, 2 = could not load the model release. Running time: about 30 s for 15 + 15 recordings.

```sh
# Real use (needs the approved model release in release/):
python ops/drift_check.py --release release --reference REFERENCE_CSV_FOLDER --current local/data/sources \
    --title "Week 49 uploads" --html drift-report.html --json drift-report.json
```

### What to do when it fires (playbook)

The report opens with a plain summary and lists these actions for every check that is not Stable; the statistics are folded under "Technical details".

| Check at Drift Detected | Likely cause | Action |
|---|---|---|
| Features (one or all together) | New brace batch, brace fitted differently, a new kind of patient | Find the cause. If it persists, collect labelled recordings from the new data, retrain, and re-approve through the release gate (verify, then a person approves). Until then, treat results with caution |
| "Uncertain" answers | Unfamiliar inputs: noisy sensor, loose brace, wrong recording protocol | Check brace fit and recording instructions before trusting results |
| Sensor health (creep) | Fabric warming or sensor wear | Let the brace warm up before recording; re-calibrate or replace the brace |
| Rejected uploads | Phone app, firmware or protocol change | Check the rejection reasons in the report and the recording instructions |
| Exercise mix (Changing at most) | A changed exercise programme, or mislabelling | Ask the physiotherapists whether the programme changed |

### Demo: four scenarios and a clickable index

`ops/drift_demo.py` runs five scenarios on the held-out test recordings, plus a seven-week timeline (below), and writes one report each plus `index.html`. It creates the two SIMULATED folders with `ops/make_drift_csv.py` when they are missing. Input: `knee-rehab-ml/build/app_model/demo/monitoring/` from the deployed-model build. From the repository root, in the app image:

```powershell
docker run --rm --user 0 --network none -v "${PWD}\deploy\knee-demo\ops:/app/ops:ro" -v "${PWD}\deploy\knee-demo\release:/release:ro" -v "${PWD}\knee-rehab-ml\build\app_model\demo\monitoring:/mon" -w /app --entrypoint python knee-demo:local ops/drift_demo.py --release /release --monitoring /mon --out /mon/reports
```

Then open `knee-rehab-ml/build/app_model/demo/monitoring/reports/index.html` (about 4 minutes). To show the reports in the app instead, write them to the app's drift folder: `--out` pointing at `deploy/knee-demo/local/drift` (see "In the app" below).

| Scenario | Reference → current | Verdict | What flags it |
|---|---|---|---|
| A. Same population | test half 1 → test half 2 (15 + 15 recordings) | **Stable** | nothing: AUC 0.49, "uncertain" 9.6 % → 10.3 %, creep unchanged |
| B. Sensor wear (SIMULATED) | as A, current creeps +10 %/min | **Drift Detected** | creep 17 → 32 %/min; 7 features, mainly p10/p90 (PSI up to 1.6); AUC 0.90; exercise mix Changing |
| C. New patient group | validation group P07 (30) → test group P08 (30) | **Drift Detected** | 15 of 22 features (central p10/p90 most); AUC 0.82; exercise mix Changing; creep and "uncertain" unchanged |
| D. Noisy sensor (SIMULATED) | as A, current with 3 % extra noise | **Drift Detected** | "uncertain" 9.6 % → 47 %; 13 features (slopes most); AUC 1.00 |
| E. Sicker patients (new unseen data) | milder test recordings (20, healthy + moderate) → severe ones (10), same brace | **Changing** | features, overall similarity 0.61, exercise mix; "uncertain" unchanged (9.9 % → 10.0 %) |

The app groups them: **A** is the control; **B** and **D** are *brace problems* (the model is fine, its input is damaged); **C** and **E** are *model problems* (the brace is fine, but the patients differ from those the model was tested on, so its answers get worse although the model never changes). E shows the limit of label-free monitoring: the answer key says sit-to-stands found fall from 56 to 32 in 100 (accuracy 94 % → 90 %), yet the model is no less sure of itself and the verdict is only **Changing**. Catching that for certain needs some labelled checks, for example a physiotherapist confirming a few sessions each month.

Each fault leaves a different fingerprint, which is what makes the report useful: worn sensors show as creep, a new kind of patient as moved features with unchanged sensors, and a noisy sensor as a model that stops answering. Scenario C uses new unseen data: a group of people the model never saw already looks clearly different, which matches the flexion error on new people reported in `knee-rehab-ml/docs/APP_MODEL.md`.

### Drift over time: a simulated weekly timeline

The same demo run also writes reports `T1`-`T7`, a **SIMULATED** weekly check: each week the same 15 held-out test recordings are compared with the reference, with brace wear (resistance creep) that grows week by week, until the brace is replaced in week 7. Run 1 Dec 2026:

| Week | Simulated creep added | Verdict | What fires |
|---|---|---|---|
| 1-2 | none (new brace) | **Stable** | nothing |
| 3 | +0.5 %/min | **Stable** | change too small to matter |
| 4 | +1 %/min | **Changing** | sensor health only (creep 17 → 18 %/min); no model input has moved yet |
| 5 | +2 %/min | **Drift Detected** | sensor health; 4 features; overall similarity 0.65 |
| 6 | +4 %/min | **Drift Detected** | sensor health; 6 features; overall similarity 0.76 |
| 7 | none (brace replaced) | **Stable** | nothing |

The point for the demo: the **sensor-health check is the early warning**. It fires a week before the model's inputs change, so the brace can be replaced before results suffer. The model itself is never changed: the check only reads recordings, and the simulated copies are never uploaded as patient sessions.

### In the app: two tabs

The app reads published reports read-only from the drift folder: `local/drift/` next to `compose.yaml`, mounted at `/drift` (`KNEE_DRIFT_DIR`). Physiotherapists only; the app never runs the check itself.

- **Monitoring**: the live service charts plus reports on **real uploads** (reports without the simulated flag).
- **Drift scenarios**: a five-step "How the drift check works", then the reports written by `ops/drift_demo.py` (flagged as simulated) under a SIMULATED banner: the weekly timeline and the four scenario cards.

Each card answers three questions (what happened, why, what to do); the six checks fold away, and "Full report" opens the HTML (`/monitoring/drift/NAME`, style-only, script-free security policy). Current files that are byte-identical to a reference file are left out and counted, so an upload of a reference recording cannot make the sets look alike.

**Report on the real uploads.** The app stores uploads in its data volume (`/data/sources`). From the repository root, with the app running:

```powershell
docker run --rm --user 0 --network none -v knee-demo_knee-data:/data:ro -v "${PWD}\deploy\knee-demo\ops:/app/ops:ro" -v "${PWD}\deploy\knee-demo\release:/release:ro" -v "${PWD}\knee-rehab-ml\build\app_model\demo\monitoring:/mon:ro" -v "${PWD}\deploy\knee-demo\local\drift:/out" -w /app --entrypoint python knee-demo:local ops/drift_check.py --release /release --reference /mon/reference_test_half --current /data/sources --title "Uploads to date" --json /out/uploads.json --html /out/uploads.html
```

The reference here is test sessions 1-5 of each class; at least 5 uploaded recordings are needed for a verdict.

To publish one check, write its JSON and HTML with the same name into the folder:

```sh
python ops/drift_check.py --release release --reference REFERENCE_CSV_FOLDER --current CURRENT_CSV_FOLDER \
    --series "Weekly uploads" --period "Week 49" --title "Week 49" \
    --json local/drift/week49.json --html local/drift/week49.html
```

To publish the whole demo (scenarios A-D and the timeline), from the repository root:

```powershell
docker run --rm --user 0 --network none -v "${PWD}\deploy\knee-demo\ops:/app/ops:ro" -v "${PWD}\deploy\knee-demo\release:/release:ro" -v "${PWD}\knee-rehab-ml\build\app_model\demo\monitoring:/mon" -v "${PWD}\deploy\knee-demo\local\drift:/out" -w /app --entrypoint python knee-demo:local ops/drift_demo.py --release /release --monitoring /mon --out /out
```

Then open **Monitoring** in the app (the page reads the folder each time it opens; no restart needed).

Note on creep: the simulated recordings already have a rising resting baseline (about 17 %/min, because the repetitions are stitched from different source sessions), so the check compares the change between the two sets rather than the absolute value.

### Simulated drift files

`ops/make_drift_csv.py` writes **SIMULATED** copies of recordings. Only the six knee resistance columns change; the files are still valid uploads. Label them as simulated wherever they appear.

| Scenario | What it imitates | `--strength` (default) |
|---|---|---|
| `sensor-drift` | Fabric sensors creep upward during a session (the known issue in our data) | % per minute (10) |
| `sensitivity` | A different brace that reacts more or less strongly to the same bend | gain (1.5) |
| `noise` | A noisier sensor | noise as a fraction of the reading (0.02) |

A uniformly "more resistive" brace is **not** a scenario, because the app's rest-scaling cancels it out, so the model cannot see it.

```sh
python ops/make_drift_csv.py REFERENCE_CSV_FOLDER drifted/ --scenario sensor-drift
python ops/drift_check.py --release release --reference REFERENCE_CSV_FOLDER --current drifted/
```

## 5. Live metrics: is the running app healthy?

`GET /v1/metrics` is built into the app. It is for **physiotherapist accounts only** (patients get 403, signed-out users get 401). Open it in the browser while signed in as a physiotherapist, e.g. `https://localhost:8443/v1/metrics`.

| Section | What it shows | Where it comes from |
|---|---|---|
| `requests` | Total requests; counts per status class (2xx/4xx/5xx); server-error rate; p50/p95/max latency over the last 2,000 requests; counts per route and status | In memory; resets when the app restarts |
| `jobs` | Sessions per status; queue depth; running jobs; finished jobs; failure rate; p50/p95 queue wait | SQLite, so it survives restarts |
| `model` | Whether analysis is available; the approved model version; why analysis is off, if it is | The loaded release |

Every request also writes one JSON log line with the method, the **route template** (e.g. `/v1/sessions/{identifier}`), the status and the duration. Concrete IDs, file names, usernames and query strings are never logged. To read the logs: `docker compose logs app`.

**Suggested alert levels for the demo**, matching the load-test targets above:
- server-error rate above 1 %;
- `GET` p95 above 300 ms;
- queue depth at 9 (the pending-job limit, so new uploads get "busy");
- job failure rate above 10 %;
- `model.analysis_ready` false.

There is no Prometheus or Grafana, on purpose: one JSON endpoint and the drift report cover the course's monitoring requirement for a single-machine demo.
