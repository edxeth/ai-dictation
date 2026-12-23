from __future__ import annotations

import json
import os
import socket
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from local_ai_dictation.bridge import DictationBridgeController
from local_ai_dictation.types import TranscriptionResult

ROOT = Path(__file__).resolve().parents[1]
TOGGLE_SCRIPT = ROOT / "integrations" / "hyprland" / "local-ai-dictation-toggle.sh"


class _FailedToggleHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802 - stdlib handler interface
        body = b'{"ok":true}'
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802 - stdlib handler interface
        body = json.dumps(
            {
                "state": "error",
                "last_error": (
                    "MODEL_TRANSCRIBE_FAILED: Willow result timeout. "
                    "Recording kept: /state/recordings/dictation-1.wav"
                ),
                "history": [{"payload": {"transcript": "private words"}}],
            }
        ).encode("utf-8")
        self.send_response(500)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args: object) -> None:
        return


class _AuthFailureHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802 - stdlib handler interface
        body = json.dumps({"ok": True, "bridge": {"model_loading": False}}).encode(
            "utf-8"
        )
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802 - stdlib handler interface
        body = json.dumps(
            {
                "state": "error",
                "last_error": (
                    "WILLOW_AUTH_REQUIRED: Willow session expired. Run `local-ai-dictation willow-session login` "
                    "(HTTP 400: Invalid Refresh Token). "
                    "Recording kept: /state/recordings/dictation-3.wav"
                ),
                "last_error_code": "WILLOW_AUTH_REQUIRED",
                "auth_required": True,
            }
        ).encode("utf-8")
        self.send_response(500)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args: object) -> None:
        return


class _LoadingBridgeState:
    def __init__(self) -> None:
        self.health_requests = 0
        self.posts_after_ready = 0


class _LoadingThenReadyHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802 - stdlib handler interface
        state = self.server.state
        state.health_requests += 1
        loading = state.health_requests < 3
        body = json.dumps(
            {
                "ok": True,
                "bridge": {"model_loading": loading, "model_loaded": not loading},
                "session": {"state": "stopped"},
            }
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802 - stdlib handler interface
        state = self.server.state
        if state.health_requests < 3:
            body = b'{"error":"invalid_state","detail":"Model is still loading or warming"}'
            self.send_response(409)
        else:
            state.posts_after_ready += 1
            body = b'{"state":"starting"}'
            self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args: object) -> None:
        return


def test_hyprland_toggle_surfaces_bridge_failure(tmp_path: Path):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FailedToggleHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    state_home = tmp_path / "state"
    env = os.environ.copy()
    env.update(
        {
            "HOME": str(tmp_path / "home"),
            "PATH": "/bin",
            "XDG_STATE_HOME": str(state_home),
            "LOCAL_AI_DICTATION_BRIDGE_URL": f"http://127.0.0.1:{server.server_address[1]}",
            "LOCAL_AI_DICTATION_BRIDGE_LAUNCHER": str(tmp_path / "missing-bridge"),
        }
    )

    try:
        result = subprocess.run(
            ["/bin/bash", str(TOGGLE_SCRIPT)],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=1)

    assert result.returncode == 1
    assert "MODEL_TRANSCRIBE_FAILED: Willow result timeout" in result.stderr
    log = (state_home / "local-ai-dictation" / "hotkey.log").read_text(encoding="utf-8")
    assert "MODEL_TRANSCRIBE_FAILED: Willow result timeout" in log
    assert "/state/recordings/dictation-1.wav" in log
    # The answer also holds the history; transcripts must not reach the log.
    assert "private words" not in log


def test_hyprland_toggle_waits_for_bridge_warmup(tmp_path: Path):
    state = _LoadingBridgeState()
    server = ThreadingHTTPServer(("127.0.0.1", 0), _LoadingThenReadyHandler)
    server.state = state
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    state_home = tmp_path / "state"
    env = os.environ.copy()
    env.update(
        {
            "HOME": str(tmp_path / "home"),
            "PATH": "/bin",
            "XDG_STATE_HOME": str(state_home),
            "LOCAL_AI_DICTATION_BRIDGE_URL": f"http://127.0.0.1:{server.server_address[1]}",
            "LOCAL_AI_DICTATION_BRIDGE_LAUNCHER": str(tmp_path / "missing-bridge"),
        }
    )

    try:
        result = subprocess.run(
            ["/bin/bash", str(TOGGLE_SCRIPT)],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=1)

    # A toggle that reaches the bridge during warmup is sent again once the
    # model is ready, so the key press is not lost.
    assert result.returncode == 0
    assert state.health_requests >= 3
    assert state.posts_after_ready == 1


class _ReadyBridgeState:
    def __init__(self) -> None:
        self.health_requests = 0
        self.toggle_requests = 0


class _ReadyBridgeHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802 - stdlib handler interface
        self.server.state.health_requests += 1
        body = b'{"ok":true,"bridge":{"model_loading":false}}'
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802 - stdlib handler interface
        self.server.state.toggle_requests += 1
        body = b'{"state":"starting"}'
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args: object) -> None:
        return


# Requirement: recording starts as soon as possible after the key press, so a
# running, ready bridge gets the toggle with no health check in front of it.
def test_hyprland_toggle_sends_toggle_first_to_ready_bridge(tmp_path: Path):
    state = _ReadyBridgeState()
    server = ThreadingHTTPServer(("127.0.0.1", 0), _ReadyBridgeHandler)
    server.state = state
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    env = os.environ.copy()
    env.update(
        {
            "HOME": str(tmp_path / "home"),
            "PATH": "/bin",
            "XDG_STATE_HOME": str(tmp_path / "state"),
            "LOCAL_AI_DICTATION_BRIDGE_URL": f"http://127.0.0.1:{server.server_address[1]}",
            "LOCAL_AI_DICTATION_BRIDGE_LAUNCHER": str(tmp_path / "missing-bridge"),
        }
    )

    try:
        result = subprocess.run(
            ["/bin/bash", str(TOGGLE_SCRIPT)],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=1)

    assert result.returncode == 0
    assert state.toggle_requests == 1
    assert state.health_requests == 0


def test_hyprland_toggle_health_hang_returns(tmp_path: Path):
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    accepted = threading.Event()

    def accept_and_hang() -> None:
        connection, _address = listener.accept()
        accepted.set()
        time.sleep(5)
        connection.close()

    accepter = threading.Thread(target=accept_and_hang, daemon=True)
    accepter.start()
    state_home = tmp_path / "state"
    env = os.environ.copy()
    env.update(
        {
            "HOME": str(tmp_path / "home"),
            "PATH": "/bin",
            "XDG_STATE_HOME": str(state_home),
            "LOCAL_AI_DICTATION_BRIDGE_URL": f"http://127.0.0.1:{port}",
            "LOCAL_AI_DICTATION_BRIDGE_LAUNCHER": str(tmp_path / "missing-bridge"),
            "LOCAL_AI_DICTATION_HEALTH_CURL_MAX_TIME": "1",
            "LOCAL_AI_DICTATION_BRIDGE_START_ATTEMPTS": "1",
            "LOCAL_AI_DICTATION_TOGGLE_CURL_MAX_TIME": "1",
        }
    )

    started = time.monotonic()
    try:
        result = subprocess.run(
            ["/bin/bash", str(TOGGLE_SCRIPT)],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
        )
    finally:
        listener.close()

    assert time.monotonic() - started < 6
    assert result.returncode == 1
    assert accepted.is_set()


class _StopTimeoutHandler(_FailedToggleHandler):
    def do_POST(self) -> None:  # noqa: N802 - stdlib handler interface
        body = json.dumps(
            {
                "error": "timeout",
                "detail": (
                    "Timed out waiting for session to stop. "
                    "Recording kept: /state/recordings/dictation-2.wav"
                ),
            }
        ).encode("utf-8")
        self.send_response(504)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class _CrashingHandler(_FailedToggleHandler):
    def do_POST(self) -> None:  # noqa: N802 - stdlib handler interface
        return


# The hotkey shows the bridge's own error and where the recording is, without
# its error code. It once blamed the connection to Willow for every failure.
@pytest.mark.parametrize(
    ("handler", "expected"),
    [
        pytest.param(
            _FailedToggleHandler,
            [
                "Willow result timeout. Recording kept: /state/recordings/dictation-1.wav"
            ],
            id="session-error",
        ),
        pytest.param(
            _StopTimeoutHandler,
            [
                "Timed out waiting for session to stop. "
                "Recording kept: /state/recordings/dictation-2.wav"
            ],
            id="stop-timeout",
        ),
        pytest.param(
            _CrashingHandler,
            [
                "The dictation bridge did not answer",
                f"stays in /tmp/local-ai-dictation-{os.getuid()}",
            ],
            id="bridge-died",
        ),
    ],
)
def test_hyprland_toggle_notifies_with_the_real_error(
    tmp_path: Path, handler, expected
):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    stub_bin = tmp_path / "bin"
    stub_bin.mkdir()
    notify_stub = stub_bin / "notify-send"
    notify_stub.write_text(
        '#!/bin/bash\nprintf \'%s\\n\' "$*" >> "$STUB_LOG/notify-send.args"\n',
        encoding="utf-8",
    )
    notify_stub.chmod(0o755)

    state_home = tmp_path / "state"
    env = os.environ.copy()
    env.pop("TMPDIR")  # the default folder is /tmp
    env.update(
        {
            "HOME": str(tmp_path / "home"),
            "PATH": f"{stub_bin}:/bin",
            "XDG_STATE_HOME": str(state_home),
            "STUB_LOG": str(tmp_path),
            "LOCAL_AI_DICTATION_BRIDGE_URL": f"http://127.0.0.1:{server.server_address[1]}",
            "LOCAL_AI_DICTATION_BRIDGE_LAUNCHER": str(tmp_path / "missing-bridge"),
        }
    )

    try:
        result = subprocess.run(
            ["/bin/bash", str(TOGGLE_SCRIPT)],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=1)

    assert result.returncode == 1
    notify_args = (tmp_path / "notify-send.args").read_text(encoding="utf-8")
    assert all(part in notify_args for part in expected)
    assert "MODEL_TRANSCRIBE_FAILED" not in notify_args
    assert "connection to Willow" not in notify_args
    assert "private words" not in notify_args


def test_hyprland_toggle_auth_failure_notification_copies_login_command(tmp_path: Path):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _AuthFailureHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    stub_bin = tmp_path / "bin"
    stub_bin.mkdir()
    notify_stub = stub_bin / "notify-send"
    notify_stub.write_text(
        "\n".join(
            [
                "#!/bin/bash",
                'printf "%s " "$@" >> "$STUB_LOG/notify-send.args"',
                'echo >> "$STUB_LOG/notify-send.args"',
                "echo copy",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    notify_stub.chmod(0o755)
    wl_copy_stub = stub_bin / "wl-copy"
    wl_copy_stub.write_text(
        "\n".join(
            [
                "#!/bin/bash",
                'cat > "$STUB_LOG/clipboard"',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    wl_copy_stub.chmod(0o755)

    state_home = tmp_path / "state"
    env = os.environ.copy()
    env.update(
        {
            "HOME": str(tmp_path / "home"),
            "PATH": f"{stub_bin}:/bin",
            "XDG_STATE_HOME": str(state_home),
            "STUB_LOG": str(tmp_path),
            "LOCAL_AI_DICTATION_BRIDGE_URL": f"http://127.0.0.1:{server.server_address[1]}",
            "LOCAL_AI_DICTATION_BRIDGE_LAUNCHER": str(tmp_path / "missing-bridge"),
        }
    )

    try:
        result = subprocess.run(
            ["/bin/bash", str(TOGGLE_SCRIPT)],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=1)

    assert result.returncode == 1
    assert "WILLOW_AUTH_REQUIRED" in result.stderr

    clipboard = tmp_path / "clipboard"
    deadline = time.time() + 2.0
    while time.time() < deadline and not clipboard.exists():
        time.sleep(0.05)
    assert (
        clipboard.read_text(encoding="utf-8")
        == "local-ai-dictation willow-session login"
    )

    notify_args = (tmp_path / "notify-send.args").read_text(encoding="utf-8")
    assert "--action" in notify_args
    assert "copy=Copy sign-in command" in notify_args
    assert "Willow session expired" in notify_args
    assert (
        "Sign in again. Click to copy: local-ai-dictation willow-session login"
        in notify_args
    )
    assert "Recording kept: /state/recordings/dictation-3.wav" in notify_args


class _TranscriptMentionsLoadingHandler(BaseHTTPRequestHandler):
    """A bridge whose session payload quotes the warmup error in transcript text."""

    def do_GET(self) -> None:  # noqa: N802 - stdlib handler interface
        self.server.state.health_requests += 1
        body = b'{"ok":true,"bridge":{"model_loading":false}}'
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802 - stdlib handler interface
        self.server.state.toggle_requests += 1
        quoted = (
            '{"error": "invalid_state", "detail": "Model is still loading or warming"}'
        )
        transcript = {"schema_version": 1, "transcript": quoted}
        body = json.dumps(
            {
                "schema_version": 1,
                "state": "stopped" if self.server.status == 200 else "error",
                "last_transcript": transcript,
                "last_error": None if self.server.status == 200 else quoted,
                "history": [{"id": "tx-1", "payload": transcript}],
            }
        ).encode("utf-8")
        self.send_response(self.server.status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args: object) -> None:
        return


# Requirement: one key press toggles once. Only the bridge's own warmup error
# body triggers a resend; the same words in transcript, history or an error
# field must not start a second toggle (which would reopen the microphone).
@pytest.mark.parametrize("status", [200, 500])
def test_hyprland_toggle_does_not_resend_when_transcript_quotes_warmup_error(
    tmp_path: Path, status: int
):
    state = _ReadyBridgeState()
    server = ThreadingHTTPServer(("127.0.0.1", 0), _TranscriptMentionsLoadingHandler)
    server.state = state
    server.status = status
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    env = os.environ.copy()
    env.update(
        {
            "HOME": str(tmp_path / "home"),
            "PATH": "/bin",
            "XDG_STATE_HOME": str(tmp_path / "state"),
            "LOCAL_AI_DICTATION_BRIDGE_URL": f"http://127.0.0.1:{server.server_address[1]}",
            "LOCAL_AI_DICTATION_BRIDGE_LAUNCHER": str(tmp_path / "missing-bridge"),
        }
    )

    try:
        subprocess.run(
            ["/bin/bash", str(TOGGLE_SCRIPT)],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=1)

    assert state.toggle_requests == 1


class _StopResponseHandler(BaseHTTPRequestHandler):
    """Answers the toggle with the real bridge's session payload."""

    def do_POST(self) -> None:  # noqa: N802 - stdlib handler interface
        controller = self.server.controller
        if self.server.finish_on_stop is not None:
            controller._complete_session(self.server.finish_on_stop)
        body = json.dumps(controller.get_session_payload()).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args: object) -> None:
        return


_CUT_OFF = TranscriptionResult(
    text="The words before the cut",
    device="dgpu",
    metadata={"backend": "cohere", "truncated": "output truncated (status 18)"},
)
_UNREADABLE_PART = TranscriptionResult(
    text="Some of the words",
    device="cloud",
    metadata={
        "backend": "willow",
        "warning": "Text may be missing. Recording kept: /state/dictation-4.wav",
    },
)
_COMPLETE = TranscriptionResult(
    text="All the words", device="dgpu", metadata={"backend": "cohere"}
)


# F2: a hotkey stop whose transcript is incomplete tells the user once, with the
# bridge's warning when there is one. An incomplete transcript from an earlier
# press (still in the payload as last_transcript and in history) and a complete
# one stay silent.
@pytest.mark.parametrize(
    ("earlier", "on_stop", "notified"),
    [
        pytest.param(None, _CUT_OFF, "end may be missing", id="cut-off-now"),
        pytest.param(
            None, _UNREADABLE_PART, "kept: /state/dictation-4.wav", id="warning-now"
        ),
        pytest.param(_CUT_OFF, _COMPLETE, None, id="complete-after-cut-off"),
        pytest.param(_CUT_OFF, None, None, id="cut-off-from-earlier-press"),
    ],
)
def test_hyprland_toggle_notifies_when_the_stopped_transcript_is_incomplete(
    tmp_path: Path, earlier, on_stop, notified
):
    controller = DictationBridgeController(backend="cohere")
    if earlier is not None:
        controller._complete_session(earlier)
    server = ThreadingHTTPServer(("127.0.0.1", 0), _StopResponseHandler)
    server.controller = controller
    server.finish_on_stop = on_stop
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    stub_bin = tmp_path / "bin"
    stub_bin.mkdir()
    notify_stub = stub_bin / "notify-send"
    notify_stub.write_text(
        '#!/bin/bash\nprintf \'%s\\n\' "$*" >> "$STUB_LOG/notify-send.args"\n',
        encoding="utf-8",
    )
    notify_stub.chmod(0o755)

    env = os.environ.copy()
    env.update(
        {
            "HOME": str(tmp_path / "home"),
            "PATH": f"{stub_bin}:/bin",
            "XDG_STATE_HOME": str(tmp_path / "state"),
            "STUB_LOG": str(tmp_path),
            "LOCAL_AI_DICTATION_BRIDGE_URL": f"http://127.0.0.1:{server.server_address[1]}",
            "LOCAL_AI_DICTATION_BRIDGE_LAUNCHER": str(tmp_path / "missing-bridge"),
        }
    )

    try:
        result = subprocess.run(
            ["/bin/bash", str(TOGGLE_SCRIPT)],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=1)
        controller.shutdown()

    assert result.returncode == 0, result.stderr
    notify_log = tmp_path / "notify-send.args"
    notifications = (
        notify_log.read_text(encoding="utf-8").splitlines()
        if notify_log.exists()
        else []
    )
    if notified:
        assert len(notifications) == 1
        assert notified in notifications[0]
    else:
        assert notifications == []
