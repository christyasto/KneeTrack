"""Live exercise guess over a WebSocket (/v1/live), from both knees (6 sensors).

The browser connects to the two knee boards by Web Bluetooth, decodes each packet and forwards it here as
{"leg": "left"|"right", "t": [s, ...], "ohms": [[lateral, central, medial], ...]}. The server keeps one LiveBoth
per connection and answers with one guess for the person, {"time", "label", "probabilities"}, every 0.1 s once
both knees have sent 2 s of signal. {"type": "reset"} starts again (the next second recalibrates both knees).

live_both.py and live_window.py are copied unchanged from knee-rehab-ml/src/kneeml/. The model file is built
there by scripts/run_live_both.py and is optional: without it the live page says so and the rest of the app is
unaffected.
"""
import json
import logging
import math
from pathlib import Path

from starlette.concurrency import run_in_threadpool
from starlette.websockets import WebSocketDisconnect

from .auth import authenticate, same_origin
from .common import AppError, canonical
from .live_both import LEGS, LiveBoth
from .live_window import ForestArrays

LOG = logging.getLogger("knee.live")
MAX_MESSAGE_CHARS = 16_384   # one packet is about 400 characters
MAX_SAMPLES = 64             # one packet carries 8 samples
POLICY_VIOLATION = 1008      # WebSocket close code for "not allowed"


def load_model(path):
    """The two-knee live forest, or None if it is not installed (the live page then reports that)."""
    if path is None or not Path(path).is_file():
        return None
    try:
        model = ForestArrays.load(path)
        if model.meta.get("knees") != 2:
            raise ValueError("not a two-knee model")
        return model
    except (OSError, ValueError, KeyError):
        LOG.warning(canonical({"event": "live_model_unreadable"}))
        return None


def parse(text):
    """One message -> ("reset", None, None) or ("data", leg, (t, ohms)). ValueError explains anything else."""
    if len(text) > MAX_MESSAGE_CHARS:
        raise ValueError("Message too large")
    message = json.loads(text)
    if not isinstance(message, dict):
        raise ValueError("Send a JSON object")
    if message.get("type") == "reset":
        return "reset", None, None
    if message.get("leg") not in LEGS:
        raise ValueError("leg must be 'left' or 'right'")
    t, ohms = message.get("t"), message.get("ohms")
    if (not isinstance(t, list) or not isinstance(ohms, list) or not 1 <= len(t) <= MAX_SAMPLES
            or len(t) != len(ohms) or any(not isinstance(row, list) or len(row) != 3 for row in ohms)):
        raise ValueError("Send t (seconds) and ohms ([lateral, central, medial] for each t)")
    values = t + [v for row in ohms for v in row]
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
        raise ValueError("t and ohms must be finite numbers")
    if any(v <= 0 for row in ohms for v in row):
        raise ValueError("A channel reads 0 ohm (short circuit or loose connector); packet skipped")
    return "data", message["leg"], (t, ohms)


async def live_socket(websocket, app):
    settings = app.state.settings
    try:
        same_origin(websocket, settings)   # blocks other web sites from opening the socket with our cookie
        authenticate(websocket, app.state.repo, settings)
    except AppError:
        await websocket.close(code=POLICY_VIOLATION)
        return
    await websocket.accept()
    model = app.state.live_model
    if model is None:
        await websocket.send_json({"ready": False, "error": "The live model is not installed on the server."})
        await websocket.close()
        return
    await websocket.send_json({"ready": True, "knees": 2, "window_s": model.meta["window_s"],
                               "hop_s": model.meta["hop_s"], "classes": model.classes})
    live = LiveBoth(model)
    try:
        while True:
            try:
                kind, leg, data = parse(await websocket.receive_text())
            except (ValueError, KeyError) as error:   # KeyError: a binary frame instead of text
                await websocket.send_json({"error": str(error)})
                continue
            if kind == "reset":
                live = LiveBoth(model)
                continue
            try:
                guesses = await run_in_threadpool(live.push, leg, *data)
            except ValueError as error:          # that knee's calibration second was not still
                live = LiveBoth(model)           # a failed session is replaced, never reused
                await websocket.send_json({"leg": leg, "error": str(error), "calibration": True})
                continue
            for guess in guesses:
                await websocket.send_json(guess)
    except WebSocketDisconnect:
        pass
