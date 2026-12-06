# Live demo setup: knee brace -> browser -> live guess on screen

How to run the live exercise guess in the web app (`deploy/knee-demo`, page **Live brace** at `/live`). The model
itself (how it works, how it was tested, its limits) is in [LIVE_MODEL.md](LIVE_MODEL.md); this page is about running
it live.

> **The demo uses a different model:** two knees, trained on real brace recordings and personalised to the presenter
> on purpose, since the live demo is a proof of concept that the brace-to-screen chain works in real time, not a test of
> accuracy on new people. See [LIVE_REAL_MODEL.md](LIVE_REAL_MODEL.md) for what it is and how it was scored. Build it with
> `python scripts\run_live_real.py`, then copy `build\live_real\live_both_model.npz` to `deploy\knee-demo\local\live\`.

```mermaid
flowchart LR
    B["Knee board<br/>ESP32C3WY_Regulated<br/>100 Hz, 8 samples / packet"] -- "BLE notify<br/>124 bytes, 12.5 / s" --> W["Browser (Chrome / Edge)<br/>live.js: Web Bluetooth,<br/>decode as NeatSearch"]
    W -- "WebSocket /v1/live<br/>{leg, t, ohms}" --> S["Server: live.py<br/>one LiveClassifier per leg"]
    S -- "{leg, time, label, probabilities}<br/>10 / s per leg" --> W
    W --> D["Screen: label shown once<br/>3 guesses agree"]
```

The browser only decodes and forwards; the model runs on the server, in the same Python as the rest of the app.
One knee board per leg is enough (the model uses the three textile channels only; thigh boards are not needed).

| Part | File (`deploy/knee-demo/`) |
|---|---|
| Page and Bluetooth decoding | `knee_demo/web/live.html`, `knee_demo/web/live.js` |
| WebSocket route and message checks | `knee_demo/live.py` (route `/v1/live` in `knee_demo/app.py`) |
| The classifier | `knee_demo/live_window.py`, an unchanged copy of `src/kneeml/live_window.py` (NumPy only) |
| Model file | `local/live/live_window_model.npz` (not committed), mounted read-only at `/live` |
| Tests | `tests/test_live.py` |

## What you need

| | |
|---|---|
| Boards | Knee boards flashed with `D:\PCB-Software\Arduinos\ESP32C3WY_Regulated` (no firmware change needed) |
| Browser | Chrome or Edge on Windows, macOS, Android or ChromeOS. **Not** Safari, any iPhone browser, or Firefox (no Web Bluetooth) |
| Page origin | `https://localhost:8443` with the mkcert certificate from setup (Web Bluetooth needs a secure context; the page says if it is not one) |
| Server | The app image rebuilt after this change (it adds the `websockets` package) and the model file (step 1) |

## Run it

1. **Build the model** (in `knee-rehab-ml`, about 4 minutes) and copy it into the app:

   ```powershell
   python scripts\run_live_window.py
   copy build\live_window\live_window_model.npz ..\deploy\knee-demo\local\live\
   ```

   The script refuses to export unless a test recording replayed in 8-sample packets through `LiveClassifier` agrees
   with the offline evaluation ([`live_check.json`](../reports/live_window/live_check.json)), so the file you copy
   is the one that was tested. The server loads it at start-up; after replacing it, restart the app.

2. **Rebuild and start the app** (in `deploy/knee-demo`):

   ```powershell
   docker build --target production -t knee-demo:local .
   .\scripts\run.ps1 -Action Start
   ```

3. **Try it without the brace first.** Sign in, open **Live brace**, open *No brace? Replay a recording*, choose
   `release/fixtures/V23B10001.csv` and press **Replay** (it plays both knees). Labels should appear after 2 s.

4. **With the brace.** Turn both boards on. Press **Connect board** on the *Left knee* card and pick the left board,
   then the same on the *Right knee* card (tick *Show all devices* if a board is not listed). Bend each knee: only
   its own trace should move. Straighten both legs, keep still, press the one **Start (hold still)**: all 6 sensors
   calibrate together. After 1 s of calibration and 1 more second, the guesses appear. **Stop** ends the session for
   both knees; **Start** again recalibrates (do this if the labels drift). One board on its own also works.

## How it works

### Browser: decode (copied from NeatSearch)

The decoding follows the phone app NeatSearch (`D:\PCB-Software\NeatSearch\lib\main.dart`, `_adcToOhms` and the
124-byte branch of the knee notification handler), so live rows match the recordings the app was built on.

**Packet layout** (little-endian): bytes 0-3 are the board's `millis()` (`base`), then 8 samples of 15 bytes. Sample
`i` starts at `b = 4 + 15*i`: three uint16 ADC slots at `b`, `b+2`, `b+4`, a quaternion (4 x int16, unused here),
and a delta byte at `b+14`. The sample time is `(base - (7 - i)*10 + delta) / 1000` s. Each ADC value becomes ohms as
`120 * adc / (4095 - adc)`, capped at 9999 (open circuit).

**Do not trust the firmware's labels for the slots.** Lateral and medial depend on the leg:

| Wire slot (bytes) | Right knee | Left knee |
|---|---|---|
| 0 (`b`, `b+1`) | Lateral | Medial |
| 1 (`b+2`, `b+3`) | Central | Central |
| 2 (`b+4`, `b+5`) | Medial | Lateral |

The board does not say which leg it is on: you pick the knee by which card's **Connect** you press. The picker shows
boards that advertise the data service (`19b10000-e8f2-537e-4f6c-d104768a1214`) or whose name starts with
`WYESP32C3`.

The page also shows, per board: packets received, **gaps in the board clock** (samples 15 ms or more apart: lost
packets), packets of the wrong size (ignored), and a warning if a channel reads 9999 Ω.

### Server: one `LiveClassifier` per leg

Messages on `/v1/live` (JSON text):

| Direction | Message |
|---|---|
| browser -> server | `{"leg": "left", "t": [s, ...], "ohms": [[lateral, central, medial], ...]}` (1-64 samples) |
| browser -> server | `{"type": "reset", "leg": "left"}`: forget this leg; the next second recalibrates |
| server -> browser | first `{"ready": true, ...}`, or `{"ready": false, "error": ...}` if no model is installed |
| server -> browser | `{"leg", "time", "label", "probabilities"}`, one per 0.1 s of signal |
| server -> browser | `{"leg", "error", "calibration": true}` if the leg moved in the first second |
| server -> browser | `{"error": ...}` for a message it refused (bad shape, non-finite numbers, a 0 Ω channel) |

- **Who may connect.** The socket needs the sign-in cookie and the app's own origin, like the other routes;
  otherwise it closes with code 1008. Messages over 16 KB, or 64 samples, are refused.
- **Calibration.** The first second of samples sets R0. The leg must be still: the same check as uploads, a
  coefficient of variation of at most 0.1.
- **Guesses.** None until 2 s of signal have arrived; then one per 0.1 s: `heel_slide`, `seated_knee_extension`,
  `sit_to_stand` or `none_detected`.
- **Memory and cost.** It keeps only the last ~14 s per leg. The forest takes about 2.7 ms per guess, so two legs
  at 10 guesses a second use well under 10% of one core, off the event loop.

### Screen: one label for both knees

The raw guess changes about 47 times a minute against 15 true changes (see [LIVE_MODEL.md](LIVE_MODEL.md)), so a
knee's label changes only once its last 3 guesses (0.3 s) agree. Each knee card shows that label and the four bars
of the latest probabilities.

**The model guesses each knee from its own 3 sensors.** The top card joins the two knees with a rule, because heel
slide and knee extension use one leg while sit-to-stand bends both knees together:

| Left knee | Right knee | Shown |
|---|---|---|
| No exercise | No exercise | No exercise |
| An exercise | No exercise | That exercise, "Left knee · other knee still" (and the same the other way round) |
| An exercise | An exercise | **Sit to stand**, "Both knees moving together" |

Why a rule and not one model over all 6 sensors: in the simulated recordings the two legs were generated
separately and do not move in step (`stitch_session` in `src/kneeml/app_recordings.py`), so a 6-sensor model
trained on them would learn the wrong relation between the knees. It needs recordings of both knees at once. The rule
is not tested on data; in a replay of a simulated recording it can show sit-to-stand when both simulated legs happen
to exercise at the same time.

## How fast it is

| Step | Time | Source |
|---|---|---|
| Board fills a packet | up to 80 ms | firmware: 8 samples at 100 Hz |
| BLE to browser, browser to server | tens of ms on a laptop | estimate, not measured |
| Forest | 2.7 ms per guess | measured |
| Right label appears in the guesses | median 0.1 s after the rep starts | test set (simulated) |
| Display hold (3 guesses agree) | +0.2-0.3 s | screen rule above |
| **Rep start to label on screen** | **about 0.3-0.6 s** | estimate from the rows above |

For comparison, the deployed rep-level model labels a rep about 2 s after the rep ends.

## Checks before the demo

- [ ] The status line on the page says "Ready" (secure context, Web Bluetooth and the model are all there).
- [ ] The replay works (step 3): rehearse it as the backup.
- [ ] Both boards appear in the picker, and the stats show no wrong-size packets.
- [ ] Left and right are not swapped: flex the left knee and only the left trace moves.
- [ ] No 9999 Ω warning (an unplugged sensor: calibration passes, but the guesses are meaningless).
- [ ] Few or no clock gaps. **The model counts samples, not time**: lost packets make its 2 s window cover more
      than 2 s. A handful is fine; a steadily climbing count means a weak link (move the laptop closer).
- [ ] Calibration passes with the leg straight and still, and fails if you move during the first second.
- [ ] Each exercise shows its label within about half a second. Sit-to-stand is the weakest: it is often called a
      heel slide.
- [ ] A 15-minute session stays connected through Caddy. If the socket drops, the page reconnects and asks you to
      press Start again.

## What it does not do yet

- **No session record.** The live guess has no severity or flexion, and the live stream is not saved. For those,
  record with the phone app and upload as usual. (Possible next step: keep the decoded rows and send them through
  the upload pipeline on Stop, in the 44-column layout `knee_demo/raw.py` checks.)
- **Not checked against NeatSearch on this machine.** The packet layout and the left/right slot swap were copied from
  the NeatSearch source; the first real test is the "flex the left knee" check above.
- **Untested on real brace data.** The model was trained and tested on simulated recordings; the real brace drifts
  20-48% within a session, more than the training data (see [LIVE_MODEL.md](LIVE_MODEL.md)).

## When something goes wrong

| Symptom | Likely cause | Fix |
|---|---|---|
| "no Web Bluetooth" on the page | Safari, iPhone, Firefox, or a page that is not HTTPS | Chrome or Edge, at `https://localhost:8443/live` |
| "The live model is not installed" | No `local/live/live_window_model.npz`, or the app was not restarted | Step 1, then `.\scripts\run.ps1 -Action Start` |
| Board not in the picker | It advertises another name and not the service | Tick *Show all devices*; check the board is on and not connected to a phone |
| Packets "of N bytes ignored" | A smaller BLE packet size was negotiated | Try another laptop or adapter; otherwise the firmware must send smaller batches |
| Calibration error at every Start | Leg moving, brace loose, or a noisy channel | Straighten the leg, wait a second, press Start again; check the brace fit |
| Everything is "No exercise" or the labels look random | R0 taken in an unusual posture, or lateral and medial swapped | Calibrate with the knees straight; check each board is connected on its own knee's card |
| Top card says sit-to-stand during a one-leg exercise | The resting knee is not still enough, so it gets an exercise label too | Rest that leg fully; check its card says "No exercise" |
| Labels flip between heel slide and sit-to-stand | Known weakness (sit-to-stand recall 0.47 on test) | Expected; say so in the demo |
| Labels drift wrong after many minutes | Sensor drift | Press Stop, then Start to recalibrate |
| "You are signed out" | Sign-in expired (8 h, or 1 h idle) | Reload and sign in |
