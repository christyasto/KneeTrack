"""Live guess WebSocket (/v1/live), both knees: sign-in and origin checks, message checks, guesses from a stream."""
import numpy as np
import pytest
from starlette.websockets import WebSocketDisconnect

from knee_demo import live
from knee_demo.auth import SESSION_COOKIE
from knee_demo.live_window import CLASSES, ForestArrays
from tests.conftest import sign_in

ORIGIN = {"Origin": "https://testserver"}


def signed_in(client, origin=ORIGIN):
    """Sign in; headers for the socket. The test client sends no Secure cookie to ws:// (a browser on https does)."""
    sign_in(client)
    return {**origin, "Cookie": f"{SESSION_COOKIE}={client.cookies.get(SESSION_COOKIE)}"}


def stump_model():
    """A one-leaf 'forest' that always says heel slide: enough to test the plumbing, not the model."""
    return ForestArrays(left=np.array([-1], np.int32), right=np.array([-1], np.int32),
                        feature=np.array([0], np.int16), threshold=np.array([0.0]),
                        value=np.array([[1.0, 0.0, 0.0, 0.0]], np.float32), roots=np.array([0], np.int32),
                        classes=CLASSES, meta={"window_s": 2.0, "hop_s": 0.1, "smoothing_frames": 1, "knees": 2})


def packets(seconds, legs=("left", "right"), moving=False):
    """8-sample packets at 100 Hz from each board in turn, as the browser sends them."""
    for start in range(0, int(seconds * 100), 8):
        t = [(start + i) / 100 for i in range(8)]
        ohms = [[100 + (40 * np.sin(2 * np.pi * x) if moving else 0), 50.0, 80.0] for x in t]
        for leg in legs:
            yield {"leg": leg, "t": t, "ohms": ohms}


def test_live_page_needs_sign_in(client):
    assert client.get("/live", follow_redirects=False).status_code == 303
    sign_in(client)
    assert "Live brace" in client.get("/live").text


def test_socket_refuses_signed_out_and_other_origins(client):
    with pytest.raises(WebSocketDisconnect) as closed, client.websocket_connect("/v1/live", headers=ORIGIN):
        pass
    assert closed.value.code == live.POLICY_VIOLATION
    headers = signed_in(client, {"Origin": "https://other.example"})
    with pytest.raises(WebSocketDisconnect), client.websocket_connect("/v1/live", headers=headers):
        pass


def test_socket_says_when_no_model_is_installed(client):
    headers = signed_in(client)
    client.app.state.live_model = None
    with client.websocket_connect("/v1/live", headers=headers) as socket:
        assert socket.receive_json()["ready"] is False


def test_both_knees_give_one_guess_every_tenth_of_a_second(client):
    headers = signed_in(client)
    client.app.state.live_model = stump_model()
    with client.websocket_connect("/v1/live", headers=headers) as socket:
        assert socket.receive_json()["knees"] == 2
        socket.send_text("not json")
        assert "error" in socket.receive_json()
        for packet in packets(2.4):                       # 1 s calibration + 2 s window -> guesses from 2.0 s
            socket.send_json(packet)
        socket.send_json({"type": "reset"})
        socket.send_json({"leg": "right", "t": [0.0], "ohms": [[0.0, 1.0, 1.0]]})
        replies = []
        while not replies or "error" not in replies[-1]:
            replies.append(socket.receive_json())
    guesses = replies[:-1]
    assert len(guesses) == 5 and all(g["label"] == "heel_slide" and "leg" not in g for g in guesses)
    assert [round(g["time"], 2) for g in guesses] == [1.99, 2.09, 2.19, 2.29, 2.39]
    assert "0 ohm" in replies[-1]["error"]


def test_one_knee_alone_gives_no_guess(client):
    headers = signed_in(client)
    client.app.state.live_model = stump_model()
    with client.websocket_connect("/v1/live", headers=headers) as socket:
        socket.receive_json()
        for packet in packets(2.4, legs=("left",)):
            socket.send_json(packet)
        socket.send_text("not json")                      # the next reply is this error: no guess came first
        assert "error" in socket.receive_json()


def test_moving_during_calibration_is_reported(client):
    headers = signed_in(client)
    client.app.state.live_model = stump_model()
    with client.websocket_connect("/v1/live", headers=headers) as socket:
        socket.receive_json()
        for packet in packets(1.2, legs=("right",), moving=True):
            socket.send_json(packet)
        reply = socket.receive_json()
    assert reply["calibration"] is True and reply["leg"] == "right"


@pytest.mark.parametrize("message", [
    '{"leg": "middle", "t": [0], "ohms": [[1, 1, 1]]}',
    '{"leg": "left", "t": [0, 0.01], "ohms": [[1, 1, 1]]}',
    '{"leg": "left", "t": [0], "ohms": [[1, 1]]}',
    '{"leg": "left", "t": [NaN], "ohms": [[1, 1, 1]]}',
    '{"leg": "left", "t": [true], "ohms": [[1, 1, 1]]}',
    "[]",
])
def test_bad_messages_are_refused(message):
    with pytest.raises(ValueError):
        live.parse(message)
