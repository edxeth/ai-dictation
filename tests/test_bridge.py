from __future__ import annotations

import importlib
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

bridge_module = importlib.import_module("local_ai_dictation.bridge")
BridgeStateError = bridge_module.BridgeStateError
DictationBridgeController = bridge_module.DictationBridgeController
TranscriptionResult = importlib.import_module(
    "local_ai_dictation.types"
).TranscriptionResult


class _ClipboardSuccess:
    def __init__(self):
        self.calls: list[str] = []

    def copy(self, text: str) -> None:
        self.calls.append(text)


class _ClipboardFailure:
    def copy(self, text: str) -> None:
        raise RuntimeError("clipboard backend unavailable")


def _runtime_loader(_backend: str, _debug: bool):
    return object(), object(), _ClipboardSuccess(), object()


def _make_runtime_loader(clipboard_module: Any):
    def _loader(_backend: str, _debug: bool):
        return object(), object(), clipboard_module, object()

    return _loader


def _make_model_loader(delay: float = 0.0, calls: list[int] | None = None):
    def _loader(config, _runtime_module, torch_module, *, status_stream=None):
        if calls is not None:
            calls.append(1)
        if status_stream is not None:
            status_stream.write("⏳ Loading model\n")
        if delay:
            time.sleep(delay)
        return object(), False, 0.0, 0.0

    return _loader


def _recorder(
    config,
    pyaudio_module,
    sample_rate=16000,
    *,
    stop_requested=None,
    status_stream=None,
):
    if status_stream is not None:
        status_stream.write("🎤 Recording...\n")
    deadline = time.time() + 2.0
    while stop_requested is not None and not stop_requested():
        if time.time() >= deadline:
            break
        time.sleep(0.01)
    return b"audio"


def _transcriber(config, model, audio_data, sample_rate, *, status_stream=None):
    if status_stream is not None:
        status_stream.write("🤖 Generating...\n")
    return (
        TranscriptionResult(text="fake transcript", device="cpu"),
        "/tmp/fake.wav",
        0.0,
        0.0,
    )


def _reserve_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _post_json(url: str) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=b"{}",
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=3) as response:
        return json.load(response)


def _wait_for_json(url: str, predicate, *, timeout: float = 3.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last_payload: dict[str, Any] | None = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3) as response:
                payload = json.load(response)
        except (urllib.error.URLError, OSError, json.JSONDecodeError):
            time.sleep(0.02)
            continue
        last_payload = payload
        if predicate(payload):
            return payload
        time.sleep(0.02)
    raise AssertionError(
        f"Timed out waiting for expected payload from {url}: {last_payload}"
    )


def test_bridge_start_rejects_double_start():
    # The model load blocks until the second start was tried, so the session is
    # still "starting" then. Without the block, a loaded machine let the worker
    # reach "recording" first, and the test failed about 1 run in 7.
    release_load = threading.Event()

    def _blocking_model_loader(
        config, _runtime_module, torch_module, *, status_stream=None
    ):
        release_load.wait(timeout=5.0)
        return object(), False, 0.0, 0.0

    controller = DictationBridgeController(
        runtime_loader=_runtime_loader,
        model_loader=_blocking_model_loader,
        recorder=_recorder,
        transcriber=_transcriber,
        transcript_timeout=1.0,
    )

    started = controller.start_session()
    assert started["state"] == "starting"

    try:
        controller.start_session()
        raise AssertionError("expected BridgeStateError")
    except BridgeStateError as exc:
        assert "starting" in str(exc)
    finally:
        release_load.set()
        controller.shutdown()


def test_bridge_waits_for_microphone_data_before_reporting_recording():
    opening = threading.Event()
    ready = threading.Event()

    def delayed_recorder(*args, **kwargs):
        opening.set()
        assert ready.wait(timeout=2)
        return _recorder(*args, **kwargs)

    controller = DictationBridgeController(
        backend="tstt",
        runtime_loader=_runtime_loader,
        model_loader=_make_model_loader(),
        recorder=delayed_recorder,
        transcriber=_transcriber,
        clipboard=False,
    )
    for _ in range(2):
        opening.clear()
        ready.clear()
        controller.start_session()
        try:
            assert opening.wait(timeout=1)
            session = controller.get_session_payload()
            assert session["state"] == "starting"
            assert session["recording_started_at"] is None
        finally:
            ready.set()
        _wait_for_state(controller, "recording")
        controller.stop_session()


def test_bridge_stop_during_model_load_cancels_cleanly():
    controller = DictationBridgeController(
        runtime_loader=_runtime_loader,
        model_loader=_make_model_loader(delay=0.15),
        recorder=_recorder,
        transcriber=_transcriber,
        transcript_timeout=1.0,
    )

    controller.start_session()
    stopped = controller.stop_session()

    assert stopped["state"] == "idle"
    assert stopped["last_transcript"]["transcript"] == ""
    assert stopped["last_transcript"]["metadata"]["cancelled_before_recording"] is True

    controller.shutdown()


def test_stop_before_microphone_ready_discards_late_audio():
    opening = threading.Event()
    cancelled = threading.Event()
    sent = []

    class Model:
        def start_streaming(self):
            return self

        def send_audio(self, data):
            sent.append(data)

        def cancel(self):
            cancelled.set()

    def recorder(*args, stop_requested, status_stream, on_audio_chunk, **kwargs):
        opening.set()
        assert cancelled.wait(timeout=1)
        assert stop_requested()
        status_stream.write("🎤 Recording...\n")
        on_audio_chunk(b"late")
        return b"late"

    controller = DictationBridgeController(
        backend="willow",
        runtime_loader=_runtime_loader,
        model_loader=lambda *args, **kwargs: (Model(), False, 0.0, 0.0),
        recorder=recorder,
    )
    controller.start_session()
    assert opening.wait(timeout=1)
    result = controller.stop_session()
    assert sent == []
    assert result["state"] == "idle"
    assert result["recording_started_at"] is None
    assert result["last_transcript"]["metadata"]["cancelled_before_recording"]


def test_bridge_stop_while_willow_handshake_pending_cancels_cleanly():
    # Capture now starts immediately, so a quick start+stop while Willow's
    # handshake is still pending lands during recording. With no audio captured
    # it must complete as a clean cancel (no error state), not a failure.
    recorder_started = threading.Event()
    allow_ready = threading.Event()
    cancelled = threading.Event()

    class StreamingSession:
        def wait_ready(self) -> None:
            allow_ready.wait(timeout=2)
            raise bridge_module.ModelError("MODEL_TRANSCRIBE_FAILED", "cancelled")

        def send_audio(self, pcm: bytes) -> None:
            return

        def finish(self) -> str:
            raise AssertionError("cancelled session must not finish")

        def cancel(self) -> None:
            cancelled.set()

    class StreamingModel:
        def start_streaming(self) -> StreamingSession:
            return StreamingSession()

    def model_loader(config, runtime_module, torch_module, *, status_stream=None):
        return StreamingModel(), False, 0.0, 0.0

    def recorder(
        config,
        pyaudio_module,
        sample_rate=16000,
        *,
        stop_requested=None,
        status_stream=None,
        on_audio_chunk=None,
    ):
        recorder_started.set()
        if status_stream is not None:
            status_stream.write("🎤 Recording...\n")
        deadline = time.monotonic() + 2.0
        while (
            stop_requested is not None
            and not stop_requested()
            and time.monotonic() < deadline
        ):
            time.sleep(0.01)
        return b""

    controller = DictationBridgeController(
        backend="willow",
        runtime_loader=_runtime_loader,
        model_loader=model_loader,
        recorder=recorder,
        transcript_timeout=1.0,
    )

    controller.start_session()
    assert recorder_started.wait(timeout=1)
    stopped = controller.stop_session()

    assert allow_ready.is_set() is False
    assert cancelled.is_set()
    assert stopped["state"] == "idle"
    assert stopped["last_transcript"]["metadata"]["cancelled_before_recording"] is True

    controller.shutdown()


def test_bridge_surfaces_willow_readiness_failure_after_audio(monkeypatch):
    recording_started = threading.Event()
    cancelled = threading.Event()

    class StreamingSession:
        def wait_ready(self) -> None:
            raise bridge_module.ModelError(
                "MODEL_TRANSCRIBE_FAILED", "Willow handshake failed"
            )

        def send_audio(self, pcm: bytes) -> None:
            return

        def finish(self) -> str:
            raise AssertionError("a session that failed readiness must not finish")

        def cancel(self) -> None:
            cancelled.set()

    class StreamingModel:
        def start_streaming(self) -> StreamingSession:
            return StreamingSession()

    def model_loader(config, runtime_module, torch_module, *, status_stream=None):
        return StreamingModel(), False, 0.0, 0.0

    def recorder(
        config,
        pyaudio_module,
        sample_rate=16000,
        *,
        stop_requested=None,
        status_stream=None,
        on_audio_chunk=None,
    ):
        if status_stream is not None:
            status_stream.write("🎤 Recording...\n")
        pcm = b"\x01\x00" * 1600
        assert on_audio_chunk is not None
        on_audio_chunk(pcm)
        recording_started.set()
        while stop_requested is not None and not stop_requested():
            time.sleep(0.01)
        return pcm

    monkeypatch.setattr(
        bridge_module, "has_probable_speech", lambda *args, **kwargs: True
    )
    controller = DictationBridgeController(
        backend="willow",
        runtime_loader=_runtime_loader,
        model_loader=model_loader,
        recorder=recorder,
        clipboard=False,
        transcript_timeout=5.0,
    )

    controller.start_session()
    assert recording_started.wait(timeout=1)
    failed = controller.stop_session()

    assert failed["state"] == "error"
    assert failed["last_error"] == "MODEL_TRANSCRIBE_FAILED: Willow handshake failed"
    assert failed["last_error_code"] == "MODEL_TRANSCRIBE_FAILED"
    assert failed["auth_required"] is False
    assert failed["last_transcript"] is None
    assert failed["history"] == []
    assert cancelled.is_set()

    controller.shutdown()


def test_bridge_marks_willow_auth_failure_as_auth_required(monkeypatch):
    recording_started = threading.Event()
    cancelled = threading.Event()

    class StreamingSession:
        def wait_ready(self) -> None:
            raise bridge_module.ModelError(
                "WILLOW_AUTH_REQUIRED",
                "Willow session expired. Run `local-ai-dictation willow-session login` (HTTP 400: Invalid Refresh Token)",
            )

        def send_audio(self, pcm: bytes) -> None:
            return

        def finish(self) -> str:
            raise AssertionError("a session that failed readiness must not finish")

        def cancel(self) -> None:
            cancelled.set()

    class StreamingModel:
        def start_streaming(self) -> StreamingSession:
            return StreamingSession()

    def model_loader(config, runtime_module, torch_module, *, status_stream=None):
        return StreamingModel(), False, 0.0, 0.0

    def recorder(
        config,
        pyaudio_module,
        sample_rate=16000,
        *,
        stop_requested=None,
        status_stream=None,
        on_audio_chunk=None,
    ):
        if status_stream is not None:
            status_stream.write("🎤 Recording...\n")
        pcm = b"\x01\x00" * 1600
        assert on_audio_chunk is not None
        on_audio_chunk(pcm)
        recording_started.set()
        while stop_requested is not None and not stop_requested():
            time.sleep(0.01)
        return pcm

    monkeypatch.setattr(
        bridge_module, "has_probable_speech", lambda *args, **kwargs: True
    )
    controller = DictationBridgeController(
        backend="willow",
        runtime_loader=_runtime_loader,
        model_loader=model_loader,
        recorder=recorder,
        clipboard=False,
        transcript_timeout=1.0,
    )

    controller.start_session()
    assert recording_started.wait(timeout=1)
    failed = controller.stop_session()

    assert failed["state"] == "error"
    assert failed["last_error_code"] == "WILLOW_AUTH_REQUIRED"
    assert failed["auth_required"] is True
    assert "willow-session login" in failed["last_error"]

    controller.shutdown()


# Bug (2026-12-09): a load error read "MODEL_IMPORT_FAILED: MODEL_IMPORT_FAILED:
# Could not load ...". Through the real model loader the code appears once,
# and an inner code such as WILLOW_AUTH_REQUIRED is kept, not relabelled.
@pytest.mark.parametrize(
    ("code", "message"),
    [
        ("MODEL_IMPORT_FAILED", "Could not load Cohere Transcribe 2: out of memory"),
        ("WILLOW_AUTH_REQUIRED", "Willow session required"),
    ],
)
def test_bridge_load_error_names_its_code_once(monkeypatch, code, message):
    dictation = importlib.import_module("local_ai_dictation.dictation")
    monkeypatch.setattr(dictation, "spinner_animation", lambda *args, **kwargs: None)

    def load_engine(config):
        raise bridge_module.ModelError(code, message)

    runtime = type("Runtime", (), {"load_engine": staticmethod(load_engine)})
    controller = DictationBridgeController(
        backend="cohere",
        runtime_loader=lambda _backend, _debug: (
            runtime,
            object(),
            _ClipboardSuccess(),
            object(),
        ),
        transcript_timeout=1.0,
    )
    controller.start_model_warmup()
    assert controller._warmup_thread is not None
    controller._warmup_thread.join(timeout=2)
    payload = controller.get_session_payload()
    controller.shutdown()

    assert payload["last_error"] == f"{code}: {message}"
    assert payload["last_error_code"] == code


def test_bridge_warmup_auth_failure_marks_health_auth_required():
    def model_loader(config, runtime_module, torch_module, *, status_stream=None):
        raise bridge_module.ModelError(
            "WILLOW_AUTH_REQUIRED",
            "Willow session required. Run `local-ai-dictation willow-session login`",
        )

    controller = DictationBridgeController(
        backend="willow",
        runtime_loader=_runtime_loader,
        model_loader=model_loader,
        transcript_timeout=1.0,
    )
    controller.start_model_warmup()
    assert controller._warmup_thread is not None
    controller._warmup_thread.join(timeout=2)

    payload = controller.get_session_payload()
    assert payload["state"] == "stopped"
    assert payload["auth_required"] is True
    assert payload["last_error_code"] == "WILLOW_AUTH_REQUIRED"


def test_bridge_retries_willow_handshake_with_captured_audio(monkeypatch):
    recording_started = threading.Event()
    sessions: list[Any] = []

    class StreamingSession:
        def __init__(self, *, fail_ready: bool):
            self.fail_ready = fail_ready
            self.sent_audio: list[bytes] = []
            self.cancelled = False

        def wait_ready(self) -> None:
            if self.fail_ready:
                raise bridge_module.ModelError(
                    "MODEL_TRANSCRIBE_FAILED",
                    "Willow transcription failed: _ssl.c:993: The handshake operation timed out",
                )

        def send_audio(self, pcm: bytes) -> None:
            self.sent_audio.append(pcm)

        def finish(self) -> str:
            return "retried transcript"

        def cancel(self) -> None:
            self.cancelled = True

    class StreamingModel:
        def start_streaming(self) -> StreamingSession:
            session = StreamingSession(fail_ready=not sessions)
            sessions.append(session)
            return session

    def model_loader(config, runtime_module, torch_module, *, status_stream=None):
        return StreamingModel(), False, 0.0, 0.0

    def recorder(
        config,
        pyaudio_module,
        sample_rate=16000,
        *,
        stop_requested=None,
        status_stream=None,
        on_audio_chunk=None,
    ):
        if status_stream is not None:
            status_stream.write("🎤 Recording...\n")
        pcm = b"\x01\x00" * 1600
        assert on_audio_chunk is not None
        on_audio_chunk(pcm)
        recording_started.set()
        while stop_requested is not None and not stop_requested():
            time.sleep(0.01)
        return pcm

    monkeypatch.setattr(
        bridge_module, "has_probable_speech", lambda *args, **kwargs: True
    )
    controller = DictationBridgeController(
        backend="willow",
        runtime_loader=_runtime_loader,
        model_loader=model_loader,
        recorder=recorder,
        clipboard=False,
        transcript_timeout=5.0,
    )

    controller.start_session()
    assert recording_started.wait(timeout=1)
    completed = controller.stop_session()

    assert completed["state"] == "idle"
    assert completed["last_error"] is None
    assert completed["last_transcript"]["transcript"] == "retried transcript"
    assert len(sessions) == 2
    assert sessions[0].cancelled is True
    assert sessions[1].sent_audio == [b"\x01\x00" * 1600]
    assert any("retrying" in line.lower() for line in completed["stderr_tail"])

    controller.shutdown()


def test_bridge_stops_recording_when_willow_ends_the_session(monkeypatch):
    # A forgotten recording once ran for two hours after Willow had closed the
    # session, so nothing could transcribe it. Capture must stop on its own.
    server_closed = threading.Event()
    recorder_result: list[str] = []

    class StreamingSession:
        def wait_ready(self) -> None:
            return

        def send_audio(self, pcm: bytes) -> None:
            server_closed.set()

        def ended_while_streaming(self) -> bool:
            return server_closed.is_set()

        def finish(self) -> str:
            raise bridge_module.ModelError(
                "MODEL_TRANSCRIBE_FAILED",
                "Willow transcription failed: received 1000 (OK) Session complete; then sent 1000 (OK) Session complete",
            )

        def cancel(self) -> None:
            return

    class StreamingModel:
        def start_streaming(self) -> StreamingSession:
            return StreamingSession()

    def model_loader(config, runtime_module, torch_module, *, status_stream=None):
        return StreamingModel(), False, 0.0, 0.0

    def recorder(
        config,
        pyaudio_module,
        sample_rate=16000,
        *,
        stop_requested=None,
        status_stream=None,
        on_audio_chunk=None,
    ):
        pcm = b"\x01\x00" * 1600
        assert on_audio_chunk is not None
        on_audio_chunk(pcm)
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if stop_requested is not None and stop_requested():
                # Real recorders poll again while draining the last audio.
                assert stop_requested()
                recorder_result.append("stopped")
                return pcm
            time.sleep(0.01)
        recorder_result.append("timed out")
        return pcm

    monkeypatch.setattr(
        bridge_module, "has_probable_speech", lambda *args, **kwargs: True
    )
    controller = DictationBridgeController(
        backend="willow",
        runtime_loader=_runtime_loader,
        model_loader=model_loader,
        recorder=recorder,
        clipboard=False,
        transcript_timeout=5.0,
    )

    controller.start_session()
    assert controller._session_finished.wait(timeout=3)
    payload = controller.get_session_payload()

    assert recorder_result == ["stopped"]
    assert payload["state"] == "error"
    assert "Session complete" in payload["last_error"]
    ended_lines = [
        line for line in payload["stderr_tail"] if "Willow ended the session" in line
    ]
    assert len(ended_lines) == 1

    controller.shutdown()


def test_willow_retry_policy_is_two_tries_then_twenty_seconds():
    assert bridge_module.WILLOW_STREAMING_RETRY_LIMIT == 2
    assert bridge_module.WILLOW_STREAMING_RETRY_DELAYS_S == (1.0, 2.0)
    assert bridge_module.WILLOW_FINALIZE_DEADLINE_S == 20.0
    config = bridge_module.DictationConfig(backend="willow")
    dns_error = bridge_module.ModelError(
        "MODEL_TRANSCRIBE_FAILED",
        "Willow transcription failed: [Errno -2] Name or service not known",
    )
    auth_error = bridge_module.ModelError(
        "MODEL_TRANSCRIBE_FAILED",
        "Willow transcription failed: server rejected WebSocket connection: HTTP 401",
    )

    assert bridge_module.DictationBridgeController._should_retry_streaming_error(
        config, dns_error, 0
    )
    assert (
        bridge_module.DictationBridgeController._should_retry_streaming_error(
            config, auth_error, 0
        )
        is False
    )


def test_bridge_retries_willow_close_frame_then_returns_text(monkeypatch):
    recording_started = threading.Event()
    sessions: list[Any] = []
    monkeypatch.setattr(bridge_module, "WILLOW_STREAMING_RETRY_DELAYS_S", (0.0, 0.0))

    class StreamingSession:
        def __init__(self, *, fail: bool):
            self.fail = fail
            self.sent_audio: list[bytes] = []
            self.cancelled = False

        def wait_ready(self) -> None:
            return

        def send_audio(self, pcm: bytes) -> None:
            self.sent_audio.append(pcm)

        def finish(self) -> str:
            if self.fail:
                raise bridge_module.ModelError(
                    "MODEL_TRANSCRIBE_FAILED",
                    "Willow transcription failed: no close frame received or sent",
                )
            return "kept the words"

        def cancel(self) -> None:
            self.cancelled = True

    class StreamingModel:
        def start_streaming(self) -> StreamingSession:
            session = StreamingSession(fail=len(sessions) < 2)
            sessions.append(session)
            return session

    def model_loader(config, runtime_module, torch_module, *, status_stream=None):
        return StreamingModel(), False, 0.0, 0.0

    def recorder(
        config,
        pyaudio_module,
        sample_rate=16000,
        *,
        stop_requested=None,
        status_stream=None,
        on_audio_chunk=None,
    ):
        if status_stream is not None:
            status_stream.write("🎤 Recording...\n")
        pcm = b"\x01\x00" * 1600
        on_audio_chunk(pcm)
        recording_started.set()
        while stop_requested is not None and not stop_requested():
            time.sleep(0.01)
        return pcm

    monkeypatch.setattr(
        bridge_module, "has_probable_speech", lambda *args, **kwargs: True
    )
    controller = DictationBridgeController(
        backend="willow",
        runtime_loader=_runtime_loader,
        model_loader=model_loader,
        recorder=recorder,
        clipboard=False,
        transcript_timeout=5.0,
    )

    controller.start_session()
    assert recording_started.wait(timeout=1)
    completed = controller.stop_session()

    assert completed["state"] == "idle"
    assert completed["last_transcript"]["transcript"] == "kept the words"
    assert len(sessions) == 3
    assert sessions[0].cancelled is True
    assert sessions[1].cancelled is True
    assert sessions[2].sent_audio == [b"\x01\x00" * 1600]

    controller.shutdown()


def test_bridge_finalize_deadline_frees_the_next_recording(monkeypatch):
    recording_started = threading.Event()
    monkeypatch.setattr(bridge_module, "WILLOW_FINALIZE_DEADLINE_S", 0.25)

    class StreamingSession:
        def __init__(self) -> None:
            self.cancelled = threading.Event()

        def wait_ready(self) -> None:
            return

        def send_audio(self, pcm: bytes) -> None:
            return

        def finish(self) -> str:
            if not self.cancelled.wait(timeout=5):
                raise AssertionError(
                    "finalize deadline did not cancel the hung Willow session"
                )
            raise bridge_module.ModelError(
                "MODEL_TRANSCRIBE_FAILED",
                "Willow transcription failed: no close frame received or sent",
            )

        def cancel(self) -> None:
            self.cancelled.set()

    class StreamingModel:
        def start_streaming(self) -> StreamingSession:
            return StreamingSession()

    def model_loader(config, runtime_module, torch_module, *, status_stream=None):
        return StreamingModel(), False, 0.0, 0.0

    def recorder(
        config,
        pyaudio_module,
        sample_rate=16000,
        *,
        stop_requested=None,
        status_stream=None,
        on_audio_chunk=None,
    ):
        if status_stream is not None:
            status_stream.write("🎤 Recording...\n")
        pcm = b"\x01\x00" * 1600
        on_audio_chunk(pcm)
        recording_started.set()
        while stop_requested is not None and not stop_requested():
            time.sleep(0.01)
        return pcm

    monkeypatch.setattr(
        bridge_module, "has_probable_speech", lambda *args, **kwargs: True
    )
    controller = DictationBridgeController(
        backend="willow",
        runtime_loader=_runtime_loader,
        model_loader=model_loader,
        recorder=recorder,
        clipboard=False,
        transcript_timeout=3.0,
    )

    controller.start_session()
    assert recording_started.wait(timeout=1)
    failed = controller.stop_session()

    assert failed["state"] == "error"
    assert "Record again, or switch the model." in failed["last_error"]
    assert controller._session_thread is not None
    assert controller._session_thread.is_alive() is False

    started = controller.start_session()
    assert started["state"] == "starting"
    controller.shutdown()


def test_bridge_retries_when_the_second_connection_also_fails(monkeypatch):
    recording_started = threading.Event()
    sessions: list[Any] = []
    monkeypatch.setattr(bridge_module, "WILLOW_STREAMING_RETRY_DELAYS_S", (0.0, 0.0))

    class StreamingSession:
        def __init__(self, index: int) -> None:
            self.index = index
            self.cancelled = False

        def wait_ready(self) -> None:
            if self.index == 1:
                raise bridge_module.ModelError(
                    "MODEL_TRANSCRIBE_FAILED",
                    "Willow transcription failed: [Errno 111] Connection refused",
                )

        def send_audio(self, pcm: bytes) -> None:
            return

        def finish(self) -> str:
            if self.index == 0:
                raise bridge_module.ModelError(
                    "MODEL_TRANSCRIBE_FAILED",
                    "Willow transcription failed: no close frame received or sent",
                )
            return "third try kept the words"

        def cancel(self) -> None:
            self.cancelled = True

    class StreamingModel:
        def start_streaming(self) -> StreamingSession:
            session = StreamingSession(len(sessions))
            sessions.append(session)
            return session

    def model_loader(config, runtime_module, torch_module, *, status_stream=None):
        return StreamingModel(), False, 0.0, 0.0

    def recorder(
        config,
        pyaudio_module,
        sample_rate=16000,
        *,
        stop_requested=None,
        status_stream=None,
        on_audio_chunk=None,
    ):
        if status_stream is not None:
            status_stream.write("🎤 Recording...\n")
        pcm = b"\x01\x00" * 1600
        on_audio_chunk(pcm)
        recording_started.set()
        while stop_requested is not None and not stop_requested():
            time.sleep(0.01)
        return pcm

    monkeypatch.setattr(
        bridge_module, "has_probable_speech", lambda *args, **kwargs: True
    )
    controller = DictationBridgeController(
        backend="willow",
        runtime_loader=_runtime_loader,
        model_loader=model_loader,
        recorder=recorder,
        clipboard=False,
        transcript_timeout=5.0,
    )

    controller.start_session()
    assert recording_started.wait(timeout=1)
    completed = controller.stop_session()

    assert len(sessions) == 3
    assert completed["state"] == "idle"
    assert completed["last_transcript"]["transcript"] == "third try kept the words"
    controller.shutdown()


def test_bridge_does_not_apply_willow_deadline_to_whisper(monkeypatch):
    recording_started = threading.Event()
    cancelled = threading.Event()
    monkeypatch.setattr(bridge_module, "WILLOW_FINALIZE_DEADLINE_S", 0.05)

    class StreamingSession:
        def wait_ready(self) -> None:
            return

        def send_audio(self, pcm: bytes) -> None:
            return

        def finish(self) -> str:
            time.sleep(0.2)
            if cancelled.is_set():
                raise AssertionError(
                    "Willow deadline cancelled a local Whisper transcription"
                )
            return "local transcript"

        def cancel(self) -> None:
            cancelled.set()

    class StreamingModel:
        def start_streaming(self) -> StreamingSession:
            return StreamingSession()

    def model_loader(config, runtime_module, torch_module, *, status_stream=None):
        return StreamingModel(), False, 0.0, 0.0

    def recorder(
        config,
        pyaudio_module,
        sample_rate=16000,
        *,
        stop_requested=None,
        status_stream=None,
        on_audio_chunk=None,
    ):
        if status_stream is not None:
            status_stream.write("🎤 Recording...\n")
        pcm = b"\x01\x00" * 1600
        on_audio_chunk(pcm)
        recording_started.set()
        while stop_requested is not None and not stop_requested():
            time.sleep(0.01)
        return pcm

    monkeypatch.setattr(
        bridge_module, "has_probable_speech", lambda *args, **kwargs: True
    )
    controller = DictationBridgeController(
        backend="whisper",
        runtime_loader=_runtime_loader,
        model_loader=model_loader,
        recorder=recorder,
        clipboard=False,
        transcript_timeout=3.0,
    )

    controller.start_session()
    assert recording_started.wait(timeout=1)
    completed = controller.stop_session()

    assert completed["state"] == "idle"
    assert completed["last_transcript"]["transcript"] == "local transcript"
    assert cancelled.is_set() is False
    controller.shutdown()


@pytest.mark.parametrize(
    "backend",
    [
        "parakeet",
        "parakeet-redux",
        "bark",
        "bark-pro",
        "cohere",
        "cohere-nano",
        "tstt",
    ],
)
def test_bridge_warms_every_local_model_engine(monkeypatch, backend):
    warmed = []
    monkeypatch.setattr(
        "local_ai_dictation.model.warmup", lambda model: warmed.append(model)
    )
    loaded = object()
    controller = DictationBridgeController(
        backend=backend,
        runtime_loader=_runtime_loader,
        model_loader=lambda *args, **kwargs: (loaded, False, 0.0, 0.0),
        recorder=_recorder,
        transcriber=_transcriber,
        transcript_timeout=1.0,
    )

    controller.start_model_warmup()
    assert controller._warmup_thread is not None
    controller._warmup_thread.join(timeout=2)

    assert warmed == [loaded]
    assert controller.get_session_payload()["model_loading"] is False
    controller.shutdown()


def test_bridge_warms_whisper_before_accepting_recording(monkeypatch):
    warmup_started = threading.Event()
    release_warmup = threading.Event()

    def warmup(model) -> None:
        warmup_started.set()
        assert release_warmup.wait(timeout=1)

    monkeypatch.setattr("local_ai_dictation.whisper.warmup", warmup)
    controller = DictationBridgeController(
        backend="whisper",
        runtime_loader=_runtime_loader,
        model_loader=_make_model_loader(),
        recorder=_recorder,
        transcriber=_transcriber,
        transcript_timeout=1.0,
    )

    controller.start_model_warmup()
    assert warmup_started.wait(timeout=1)
    try:
        controller.start_session()
        raise AssertionError("recording must wait for model warmup")
    except BridgeStateError as exc:
        assert "warming" in str(exc)

    release_warmup.set()
    deadline = time.monotonic() + 1
    while (
        controller.get_session_payload()["model_loading"]
        and time.monotonic() < deadline
    ):
        time.sleep(0.01)

    started = controller.start_session()
    assert started["state"] == "starting"
    controller.stop_session()
    controller.shutdown()


def test_bridge_reuses_loaded_model_across_sessions():
    model_calls: list[int] = []
    controller = DictationBridgeController(
        runtime_loader=_runtime_loader,
        model_loader=_make_model_loader(calls=model_calls),
        recorder=_recorder,
        transcriber=_transcriber,
        transcript_timeout=1.0,
    )

    controller.start_session()
    time.sleep(0.05)
    first = controller.stop_session()
    controller.start_session()
    time.sleep(0.05)
    second = controller.stop_session()

    assert first["last_transcript"]["transcript"] == "fake transcript"
    assert second["last_transcript"]["transcript"] == "fake transcript"
    assert len(model_calls) == 1
    assert second["model_loaded"] is True
    assert len(second["history"]) == 2

    cleared = controller.clear_history()
    assert cleared["history"] == []
    assert cleared["last_transcript"] is None

    controller.shutdown()


def test_willow_bridge_streams_audio_while_recording(monkeypatch):
    sent_audio: list[bytes] = []
    session_created = threading.Event()
    allow_ready = threading.Event()
    audio_sent = threading.Event()
    finish_called = threading.Event()
    batch_transcriber_called = False

    class StreamingSession:
        def wait_ready(self) -> None:
            assert allow_ready.wait(timeout=1)

        def send_audio(self, pcm: bytes) -> None:
            sent_audio.append(pcm)
            audio_sent.set()

        def finish(self) -> str:
            finish_called.set()
            return "streamed transcript"

        def cancel(self) -> None:
            pass

    class StreamingModel:
        def start_streaming(self) -> StreamingSession:
            session_created.set()
            return StreamingSession()

    def model_loader(config, runtime_module, torch_module, *, status_stream=None):
        return StreamingModel(), False, 0.0, 0.0

    def recorder(
        config,
        pyaudio_module,
        sample_rate=16000,
        *,
        stop_requested=None,
        status_stream=None,
        on_audio_chunk=None,
    ):
        assert sample_rate == 16000
        assert on_audio_chunk is not None
        if status_stream is not None:
            status_stream.write("🎤 Recording...\n")
        pcm = b"\x01\x00" * 1600
        on_audio_chunk(pcm)
        deadline = time.monotonic() + 2.0
        while (
            stop_requested is not None
            and not stop_requested()
            and time.monotonic() < deadline
        ):
            time.sleep(0.01)
        return pcm

    def batch_transcriber(*args, **kwargs):
        nonlocal batch_transcriber_called
        batch_transcriber_called = True
        raise AssertionError("Willow should not use batch transcription")

    monkeypatch.setattr(
        bridge_module, "has_probable_speech", lambda *args, **kwargs: True
    )
    controller = DictationBridgeController(
        backend="willow",
        runtime_loader=_runtime_loader,
        model_loader=model_loader,
        recorder=recorder,
        transcriber=batch_transcriber,
        transcript_timeout=1.0,
    )

    controller.start_session()
    assert session_created.wait(timeout=1)
    # The microphone must open immediately and stream audio while the backend
    # handshake is still pending; previously capture was blocked on wait_ready()
    # and the first ~2s of speech was never recorded.
    assert audio_sent.wait(timeout=1)
    assert allow_ready.is_set() is False
    recording = controller.get_session_payload()
    assert recording["state"] == "recording"
    assert recording["recording_started_at"] is not None

    allow_ready.set()
    completed = controller.stop_session()

    assert b"".join(sent_audio) == b"\x01\x00" * 1600
    assert finish_called.is_set()
    assert batch_transcriber_called is False
    assert completed["state"] == "idle"
    assert completed["last_transcript"]["transcript"] == "streamed transcript"
    assert completed["last_transcript"]["metadata"]["backend"] == "willow"

    controller.shutdown()


def test_whisper_bridge_uses_streaming_model(monkeypatch):
    audio_sent = threading.Event()
    finish_called = threading.Event()
    batch_called = False

    class StreamingSession:
        def wait_ready(self) -> None:
            pass

        def send_audio(self, pcm: bytes) -> None:
            audio_sent.set()

        def finish(self) -> str:
            finish_called.set()
            return "rolling transcript"

        def cancel(self) -> None:
            pass

    class StreamingModel:
        _device = "cuda"

        def start_streaming(self) -> StreamingSession:
            return StreamingSession()

    def model_loader(config, runtime_module, torch_module, *, status_stream=None):
        return StreamingModel(), True, 0.0, 0.0

    def recorder(
        config,
        pyaudio_module,
        sample_rate=16000,
        *,
        stop_requested=None,
        status_stream=None,
        on_audio_chunk=None,
    ):
        assert sample_rate == 16000
        assert on_audio_chunk is not None
        if status_stream is not None:
            status_stream.write("🎤 Recording...\n")
        pcm = b"\x01\x00" * 1600
        on_audio_chunk(pcm)
        while stop_requested is not None and not stop_requested():
            time.sleep(0.01)
        return pcm

    def batch_transcriber(*args, **kwargs):
        nonlocal batch_called
        batch_called = True
        raise AssertionError("Whisper should use rolling transcription")

    monkeypatch.setattr(
        bridge_module, "has_probable_speech", lambda *args, **kwargs: True
    )
    controller = DictationBridgeController(
        backend="whisper",
        runtime_loader=_runtime_loader,
        model_loader=model_loader,
        recorder=recorder,
        transcriber=batch_transcriber,
        transcript_timeout=1.0,
    )

    controller.start_session()
    assert audio_sent.wait(timeout=1)
    completed = controller.stop_session()

    assert finish_called.is_set()
    assert batch_called is False
    assert completed["last_transcript"]["transcript"] == "rolling transcript"
    assert completed["last_transcript"]["device"] == "cuda"
    assert completed["last_transcript"]["metadata"]["backend"] == "whisper"

    controller.shutdown()


def test_bridge_timeout_requests_cancel_without_waiting_for_whisper_worker(monkeypatch):
    finish_started = threading.Event()
    cancel_requested = threading.Event()
    release_inference = threading.Event()
    audio_sent = threading.Event()

    class StreamingSession:
        def wait_ready(self) -> None:
            pass

        def send_audio(self, pcm: bytes) -> None:
            audio_sent.set()

        def finish(self) -> str:
            finish_started.set()
            assert release_inference.wait(timeout=2)
            if cancel_requested.is_set():
                raise bridge_module.ModelError("MODEL_TRANSCRIBE_FAILED", "cancelled")
            return "late transcript"

        def cancel(self) -> None:
            cancel_requested.set()

        def wait_finished(self, timeout=None) -> bool:
            return release_inference.wait(timeout=timeout)

    class StreamingModel:
        _device = "cuda"

        def start_streaming(self) -> StreamingSession:
            return StreamingSession()

    def model_loader(config, runtime_module, torch_module, *, status_stream=None):
        return StreamingModel(), True, 0.0, 0.0

    def recorder(
        config,
        pyaudio_module,
        sample_rate=16000,
        *,
        stop_requested=None,
        status_stream=None,
        on_audio_chunk=None,
    ):
        if status_stream is not None:
            status_stream.write("🎤 Recording...\n")
        pcm = b"\x01\x00" * 1600
        on_audio_chunk(pcm)
        while stop_requested is not None and not stop_requested():
            time.sleep(0.01)
        return pcm

    monkeypatch.setattr(
        bridge_module, "has_probable_speech", lambda *args, **kwargs: True
    )
    controller = DictationBridgeController(
        backend="whisper",
        runtime_loader=_runtime_loader,
        model_loader=model_loader,
        recorder=recorder,
        transcript_timeout=0.05,
    )

    controller.start_session()
    assert audio_sent.wait(timeout=1)
    stop_started = time.monotonic()
    try:
        controller.stop_session()
        raise AssertionError("stop should time out while inference is blocked")
    except TimeoutError:
        pass
    stop_elapsed = time.monotonic() - stop_started

    assert finish_started.is_set()
    assert cancel_requested.is_set()
    assert stop_elapsed < 1.5
    assert controller._session_finished.is_set() is False

    release_inference.set()
    assert controller._session_finished.wait(timeout=1)
    controller.shutdown()


def test_bridge_retains_audio_only_when_explicitly_enabled(tmp_path: Path):
    def even_pcm_recorder(config, pyaudio_module, sample_rate=16000, **kwargs):
        return b"\x00\x00" * 200

    default_dir = tmp_path / "default"
    default_controller = DictationBridgeController(
        runtime_loader=_runtime_loader,
        model_loader=_make_model_loader(),
        recorder=even_pcm_recorder,
        transcriber=_transcriber,
        diagnostic_audio_dir=default_dir,
    )
    default_controller.start_session()
    assert default_controller._session_finished.wait(timeout=2)
    default_controller.shutdown()
    assert not default_dir.exists()

    retained_dir = tmp_path / "retained"
    retained_controller = DictationBridgeController(
        runtime_loader=_runtime_loader,
        model_loader=_make_model_loader(),
        recorder=even_pcm_recorder,
        transcriber=_transcriber,
        retain_audio=True,
        diagnostic_audio_dir=retained_dir,
    )
    retained_controller.start_session()
    assert retained_controller._session_finished.wait(timeout=2)
    retained_controller.shutdown()

    retained = sorted(retained_dir.glob("*.wav"))
    assert [path.name for path in retained] == [
        "last-capture-16k.wav",
        "last-capture-raw.wav",
    ]
    assert retained_dir.stat().st_mode & 0o777 == 0o700
    assert all(path.stat().st_mode & 0o777 == 0o600 for path in retained)


def test_bridge_records_recording_clipboard_and_paste_timestamps():
    clipboard = _ClipboardSuccess()
    paste_calls: list[str] = []

    def paste_notifier() -> bool:
        paste_calls.append(clipboard.calls[-1])
        return True

    controller = DictationBridgeController(
        runtime_loader=_make_runtime_loader(clipboard),
        model_loader=_make_model_loader(),
        recorder=_recorder,
        transcriber=_transcriber,
        transcript_timeout=1.0,
        paste_notifier=paste_notifier,
    )

    controller.start_session()
    time.sleep(0.05)
    in_progress = controller.get_session_payload()
    assert in_progress["state"] == "recording"
    assert in_progress["recording_started_at"] is not None
    assert in_progress["clipboard_copied_at"] is None
    assert in_progress["paste_dispatched_at"] is None

    completed = controller.stop_session()
    assert completed["last_transcript"]["transcript"] == "fake transcript"
    assert completed["last_completed_at"] is not None
    assert completed["clipboard_copied_at"] is not None
    assert completed["paste_dispatched_at"] is not None
    assert (
        completed["clipboard_copied_at"]
        <= completed["paste_dispatched_at"]
        <= completed["last_completed_at"]
    )
    assert clipboard.calls == ["fake transcript"]
    assert paste_calls == ["fake transcript"]

    controller.shutdown()


def test_bridge_leaves_clipboard_timestamp_unset_when_copy_fails():
    controller = DictationBridgeController(
        runtime_loader=_make_runtime_loader(_ClipboardFailure()),
        model_loader=_make_model_loader(),
        recorder=_recorder,
        transcriber=_transcriber,
        transcript_timeout=1.0,
    )

    controller.start_session()
    time.sleep(0.05)
    completed = controller.stop_session()

    assert completed["last_transcript"]["transcript"] == "fake transcript"
    assert completed["clipboard_copied_at"] is None
    assert any("Clipboard warning:" in line for line in completed["stderr_tail"])

    controller.shutdown()


def test_bridge_status_notifier_fires_on_state_changes():
    notifications: list[str] = []
    controller = DictationBridgeController(
        runtime_loader=_runtime_loader,
        model_loader=_make_model_loader(),
        recorder=_recorder,
        transcriber=_transcriber,
        transcript_timeout=1.0,
        status_notifier=lambda: notifications.append(
            controller.get_session_payload()["state"]
        ),
    )

    started = controller.start_session()
    assert started["state"] == "starting"
    time.sleep(0.05)
    completed = controller.stop_session()

    assert completed["state"] == "idle"
    assert notifications[0] == "starting"
    assert "recording" in notifications
    assert "transcribing" in notifications
    assert notifications[-1] == "idle"

    controller.shutdown()


def test_bridge_server_health_and_session_endpoints():
    controller = DictationBridgeController(
        runtime_loader=_runtime_loader,
        model_loader=_make_model_loader(),
        recorder=_recorder,
        transcriber=_transcriber,
        transcript_timeout=1.0,
    )
    server = bridge_module.make_bridge_server("127.0.0.1", 0, controller=controller)
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    port = server.server_address[1]

    try:
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/health", timeout=2
        ) as response:
            health = json.load(response)
        assert health["schema_version"] == 1
        assert health["session"]["state"] == "stopped"
        assert health["bridge"]["model_loaded"] is False

        start_request = urllib.request.Request(
            f"http://127.0.0.1:{port}/session/start",
            data=b"{}",
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(start_request, timeout=2) as response:
            started = json.load(response)
        assert started["state"] == "starting"

        time.sleep(0.05)
        stop_request = urllib.request.Request(
            f"http://127.0.0.1:{port}/session/stop",
            data=b"{}",
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(stop_request, timeout=3) as response:
            stopped = json.load(response)
        assert stopped["state"] == "idle"
        assert stopped["last_transcript"]["transcript"] == "fake transcript"
    finally:
        server.shutdown()
        server.server_close()
        controller.shutdown()
        thread.join(timeout=1)


def test_bridge_http_reports_willow_finish_failure(monkeypatch):
    recording_started = threading.Event()

    class StreamingSession:
        def wait_ready(self) -> None:
            return

        def send_audio(self, pcm: bytes) -> None:
            return

        def finish(self) -> str:
            raise bridge_module.ModelError(
                "MODEL_TRANSCRIBE_FAILED", "Willow result timeout"
            )

        def cancel(self) -> None:
            return

    class StreamingModel:
        def start_streaming(self) -> StreamingSession:
            return StreamingSession()

    def model_loader(config, runtime_module, torch_module, *, status_stream=None):
        return StreamingModel(), False, 0.0, 0.0

    def recorder(
        config,
        pyaudio_module,
        sample_rate=16000,
        *,
        stop_requested=None,
        status_stream=None,
        on_audio_chunk=None,
    ):
        if status_stream is not None:
            status_stream.write("🎤 Recording...\n")
        pcm = b"\x01\x00" * 1600
        assert on_audio_chunk is not None
        on_audio_chunk(pcm)
        recording_started.set()
        while stop_requested is not None and not stop_requested():
            time.sleep(0.01)
        return pcm

    monkeypatch.setattr(
        bridge_module, "has_probable_speech", lambda *args, **kwargs: True
    )
    controller = DictationBridgeController(
        backend="willow",
        runtime_loader=_runtime_loader,
        model_loader=model_loader,
        recorder=recorder,
        clipboard=False,
        transcript_timeout=1.0,
    )
    server = bridge_module.make_bridge_server("127.0.0.1", 0, controller=controller)
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    port = server.server_address[1]

    try:
        start_request = urllib.request.Request(
            f"http://127.0.0.1:{port}/session/start",
            data=b"{}",
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(start_request, timeout=2) as response:
            assert json.load(response)["state"] == "starting"
        assert recording_started.wait(timeout=1)

        stop_request = urllib.request.Request(
            f"http://127.0.0.1:{port}/session/toggle",
            data=b"{}",
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        try:
            urllib.request.urlopen(stop_request, timeout=3)
        except urllib.error.HTTPError as error:
            assert error.code == 500
            failed = json.load(error)
        else:
            raise AssertionError(
                "Willow finalization failures must not return HTTP 200"
            )

        assert failed["state"] == "error"
        assert failed["last_error"] == "MODEL_TRANSCRIBE_FAILED: Willow result timeout"
        assert failed["history"] == []
    finally:
        server.shutdown()
        server.server_close()
        controller.shutdown()
        thread.join(timeout=1)


# Hyprland 0.56 answers `hyprctl eval 'return 1'` with "ok" under the Lua config
# manager; the legacy manager rejects eval with this message.
LEGACY_EVAL_REPLY = "eval is only supported with the lua config manager"


@pytest.mark.parametrize(
    ("eval_reply", "window_class", "dispatch"),
    [
        pytest.param(
            "ok",
            "com.mitchellh.ghostty",
            [
                'hl.dsp.send_shortcut({ mods = "CTRL + SHIFT", key = "V", window = "activewindow" })'
            ],
            id="lua-terminal",
        ),
        pytest.param(
            "ok",
            "chromium",
            [
                'hl.dsp.send_shortcut({ mods = "CTRL", key = "V", window = "activewindow" })'
            ],
            id="lua-app",
        ),
        pytest.param(
            LEGACY_EVAL_REPLY,
            "chromium",
            ["sendshortcut", "CTRL,V,activewindow"],
            id="legacy-app",
        ),
        # herdr binds Ctrl+V to image-only paste; text paste is Ctrl+Shift+V.
        pytest.param(
            "ok",
            "herdr-app",
            [
                'hl.dsp.send_shortcut({ mods = "CTRL + SHIFT", key = "V", window = "activewindow" })'
            ],
            id="lua-herdr",
        ),
        pytest.param(
            "ok",
            "kitty",
            [
                'hl.dsp.send_shortcut({ mods = "CTRL + SHIFT", key = "V", window = "activewindow" })'
            ],
            id="lua-default-terminal",
        ),
        # Emacs scrolls on Ctrl+V and yanks the clipboard on Shift+Insert. X11
        # Emacs reports "Emacs", pgtk Emacs "emacs": classes match without case.
        pytest.param(
            LEGACY_EVAL_REPLY,
            "Emacs",
            ["sendshortcut", "SHIFT,Insert,activewindow"],
            id="legacy-emacs",
        ),
    ],
)
def test_hyprland_paste_notifier_sends_paste_in_the_active_config_dialect(
    monkeypatch, eval_reply, window_class, dispatch
):
    calls: list[list[str]] = []

    def run(command, **kwargs):
        calls.append(command)
        if command[1:] == ["-j", "activewindow"]:
            return subprocess.CompletedProcess(
                command, 0, stdout=json.dumps({"class": window_class})
            )
        if command[1] == "eval":
            return subprocess.CompletedProcess(command, 0, stdout=f"{eval_reply}\n")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(
        bridge_module.shutil,
        "which",
        lambda name: "/usr/bin/hyprctl" if name == "hyprctl" else None,
    )
    monkeypatch.setattr(bridge_module.subprocess, "run", run)

    notifier = bridge_module._build_hyprland_paste_notifier(
        {"LOCAL_AI_DICTATION_HYPRLAND_PASTE": "1"}
    )

    assert notifier is not None
    assert notifier() is True
    assert calls == [
        ["/usr/bin/hyprctl", "-j", "activewindow"],
        ["/usr/bin/hyprctl", "eval", "return 1"],
        ["/usr/bin/hyprctl", "dispatch", *dispatch],
    ]


def _record_paste_dispatch(monkeypatch, window_class: str) -> list[list[str]]:
    calls: list[list[str]] = []

    def run(command, **kwargs):
        calls.append(command)
        if command[1:] == ["-j", "activewindow"]:
            return subprocess.CompletedProcess(
                command, 0, stdout=json.dumps({"class": window_class})
            )
        if command[1] == "eval":
            return subprocess.CompletedProcess(command, 0, stdout="ok\n")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(
        bridge_module.shutil,
        "which",
        lambda name: "/usr/bin/hyprctl" if name == "hyprctl" else None,
    )
    monkeypatch.setattr(bridge_module.subprocess, "run", run)
    return calls


@pytest.mark.parametrize(
    ("shortcuts", "window_class", "mods", "key"),
    [
        # A trailing * matches every class with that prefix.
        pytest.param(
            "myterm-*=SHIFT+Insert", "myterm-dev", "SHIFT", "Insert", id="prefix"
        ),
        # A user entry overrides the default for the same class.
        pytest.param(
            "kitty=SHIFT+Insert", "kitty", "SHIFT", "Insert", id="override-default"
        ),
        pytest.param(
            " org.example.Notes = ctrl + alt + v ,",
            "org.example.notes",
            "CTRL + ALT",
            "v",
            id="spaces-and-case",
        ),
    ],
)
def test_hyprland_paste_notifier_uses_configured_paste_shortcuts(
    monkeypatch, shortcuts, window_class, mods, key
):
    calls = _record_paste_dispatch(monkeypatch, window_class)

    notifier = bridge_module._build_hyprland_paste_notifier(
        {
            "LOCAL_AI_DICTATION_HYPRLAND_PASTE": "1",
            "LOCAL_AI_DICTATION_PASTE_SHORTCUTS": shortcuts,
        }
    )

    assert notifier is not None
    assert notifier() is True
    assert calls[-1] == [
        "/usr/bin/hyprctl",
        "dispatch",
        f'hl.dsp.send_shortcut({{ mods = "{mods}", key = "{key}", window = "activewindow" }})',
    ]


@pytest.mark.parametrize(
    "entry", ["kitty", "=CTRL+V", "kitty=", "kitty=CTRL+", "kitty=HYPER+V"]
)
def test_hyprland_paste_notifier_rejects_an_invalid_paste_shortcut(monkeypatch, entry):
    monkeypatch.setattr(bridge_module.shutil, "which", lambda name: "/usr/bin/hyprctl")

    with pytest.raises(ValueError, match="LOCAL_AI_DICTATION_PASTE_SHORTCUTS") as error:
        bridge_module._build_hyprland_paste_notifier(
            {
                "LOCAL_AI_DICTATION_HYPRLAND_PASTE": "1",
                "LOCAL_AI_DICTATION_PASTE_SHORTCUTS": f"emacs=SHIFT+Insert,{entry}",
            }
        )

    assert repr(entry) in str(error.value)


def test_hyprland_paste_notifier_uses_terminal_shortcut(monkeypatch):
    calls: list[list[str]] = []

    def run(command, **kwargs):
        calls.append(command)
        if command[-1] == "activewindow":
            return subprocess.CompletedProcess(
                command, 0, stdout=json.dumps({"class": "com.mitchellh.ghostty"})
            )
        if command[1] == "eval":
            return subprocess.CompletedProcess(command, 1, stdout=LEGACY_EVAL_REPLY)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(
        bridge_module.shutil,
        "which",
        lambda name: "/usr/bin/hyprctl" if name == "hyprctl" else None,
    )
    monkeypatch.setattr(bridge_module.subprocess, "run", run)

    notifier = bridge_module._build_hyprland_paste_notifier(
        {"LOCAL_AI_DICTATION_HYPRLAND_PASTE": "1"}
    )

    assert notifier is not None
    assert notifier() is True
    assert calls == [
        ["/usr/bin/hyprctl", "-j", "activewindow"],
        ["/usr/bin/hyprctl", "eval", "return 1"],
        ["/usr/bin/hyprctl", "dispatch", "sendshortcut", "CTRL SHIFT,V,activewindow"],
    ]


def test_hyprland_paste_notifier_times_out_without_blocking(monkeypatch):
    monkeypatch.setattr(bridge_module.shutil, "which", lambda name: "/usr/bin/hyprctl")

    def run(command, **kwargs):
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(bridge_module.subprocess, "run", run)
    notifier = bridge_module._build_hyprland_paste_notifier(
        {"LOCAL_AI_DICTATION_HYPRLAND_PASTE": "1"}
    )

    assert notifier is not None
    assert notifier() is False


def test_build_bridge_controller_from_namespace_reads_e2e_env():
    namespace = type("Namespace", (), {"cpu": False, "clipboard": True})()

    controller = bridge_module.build_bridge_controller_from_namespace(
        namespace,
        env={
            "LOCAL_AI_DICTATION_E2E_MODE": "1",
            "LOCAL_AI_DICTATION_E2E_TRANSCRIPT": "scripted transcript",
            "LOCAL_AI_DICTATION_E2E_START_DELAY_MS": "25",
            "LOCAL_AI_DICTATION_E2E_STOP_DELAY_MS": "35",
        },
    )

    payload = controller.health_payload()
    assert payload["bridge"]["e2e_mode"] is True
    assert payload["bridge"]["model_loaded"] is True
    assert payload["session"]["model_loading"] is False
    controller.shutdown()


def test_build_bridge_controller_from_namespace_parses_numeric_input_device():
    namespace = type(
        "Namespace", (), {"cpu": False, "clipboard": True, "input_device": "7"}
    )()

    controller = bridge_module.build_bridge_controller_from_namespace(namespace, env={})

    assert controller.get_session_payload()["config"]["input_device"] == 7
    controller.shutdown()


def test_bridge_cli_e2e_mode_exposes_deterministic_session_flow():
    port = _reserve_local_port()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC)
    env["LOCAL_AI_DICTATION_E2E_MODE"] = "1"
    env["LOCAL_AI_DICTATION_E2E_TRANSCRIPT"] = "deterministic transcript"
    env["LOCAL_AI_DICTATION_E2E_START_DELAY_MS"] = "30"
    env["LOCAL_AI_DICTATION_E2E_STOP_DELAY_MS"] = "40"

    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "local_ai_dictation.cli",
            "bridge",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    try:
        health = _wait_for_json(
            f"http://127.0.0.1:{port}/health",
            lambda payload: bool(payload.get("ok")),
            timeout=5.0,
        )
        assert health["bridge"]["e2e_mode"] is True
        assert health["bridge"]["model_loaded"] is True
        assert health["session"]["state"] == "stopped"

        started = _post_json(f"http://127.0.0.1:{port}/session/start")
        assert started["state"] == "starting"

        recording = _wait_for_json(
            f"http://127.0.0.1:{port}/session",
            lambda payload: payload.get("state") == "recording",
        )
        assert recording["stderr_tail"][-1] == "🎤 Recording..."
        assert recording["recording_started_at"] is not None

        stopped = _post_json(f"http://127.0.0.1:{port}/session/stop")
        assert stopped["state"] == "idle"
        assert stopped["last_transcript"]["transcript"] == "deterministic transcript"
        assert stopped["last_transcript"]["metadata"]["e2e_mode"] is True
        assert stopped["clipboard_copied_at"] is not None
        assert len(stopped["history"]) == 1

        session = _wait_for_json(
            f"http://127.0.0.1:{port}/session",
            lambda payload: len(payload.get("history", [])) == 1,
        )
        assert (
            session["history"][0]["payload"]["transcript"] == "deterministic transcript"
        )

        toggle_started = _post_json(f"http://127.0.0.1:{port}/session/toggle")
        assert toggle_started["state"] == "starting"
        _wait_for_json(
            f"http://127.0.0.1:{port}/session",
            lambda payload: payload.get("state") == "recording",
        )
        toggle_stopped = _post_json(f"http://127.0.0.1:{port}/session/toggle")
        assert toggle_stopped["state"] == "idle"
        assert len(toggle_stopped["history"]) == 2

        cleared = _post_json(f"http://127.0.0.1:{port}/session/clear-history")
        assert cleared["history"] == []
        assert cleared["last_transcript"] is None
    finally:
        stdout = ""
        if process.poll() is None:
            process.terminate()
            try:
                stdout, _ = process.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                stdout, _ = process.communicate(timeout=5)
        assert process.returncode == 0, stdout


# Requirement: local (non-streaming) backends also start recording without the
# source format lookup: with native capture available they record at the
# model rate.
def test_non_streaming_bridge_records_at_model_rate_without_format_lookup(
    monkeypatch,
):
    rates: list[int] = []
    lookups: list[object] = []

    def recorder(config, pyaudio_module, sample_rate=16000, **kwargs):
        rates.append(sample_rate)
        return _recorder(config, pyaudio_module, sample_rate, **kwargs)

    monkeypatch.setattr(
        "local_ai_dictation.dictation.shutil.which", lambda name: f"/usr/bin/{name}"
    )
    monkeypatch.setattr(
        "local_ai_dictation.dictation.resolve_input_sample_rate",
        lambda *args: lookups.append(args) or 48000,
    )
    controller = DictationBridgeController(
        backend="parakeet",
        runtime_loader=_runtime_loader,
        model_loader=_make_model_loader(),
        recorder=recorder,
        transcriber=_transcriber,
        transcript_timeout=1.0,
    )

    controller.start_session()
    time.sleep(0.05)
    controller.stop_session()
    controller.shutdown()

    assert rates == [16000]
    assert lookups == []


def _wait_for_state(controller, state: str, timeout: float = 3.0) -> None:
    deadline = time.monotonic() + timeout
    while controller.get_session_payload()["state"] != state:
        assert time.monotonic() < deadline, f"bridge never reached {state}"
        time.sleep(0.01)


def _immediate_recorder(
    config,
    pyaudio_module,
    sample_rate=16000,
    *,
    stop_requested=None,
    status_stream=None,
):
    if status_stream is not None:
        status_stream.write("🎤 Recording...\n")
    return b"\x00\x10" * 1600


class _CutShortEngine:
    _device = "dgpu"

    def transcribe(self, audio):
        return [
            TranscriptionResult(
                text="The words before the cut",
                device="dgpu",
                metadata={"truncated": "output truncated (status 18)"},
            )
        ]


# F2/F3: through the real batch transcriber, history keeps the engine's device
# and the cut, and the bridge's status payload shows the cut to the user.
def test_bridge_history_keeps_device_and_reports_a_cut_short_transcript(
    monkeypatch,
):
    dictation = importlib.import_module("local_ai_dictation.dictation")
    monkeypatch.setattr(dictation, "spinner_animation", lambda *args, **kwargs: None)
    monkeypatch.setattr(dictation, "has_probable_speech", lambda *args, **kwargs: True)
    monkeypatch.setattr(
        bridge_module, "capture_sample_rate_for", lambda *args, **kwargs: 16000
    )
    controller = DictationBridgeController(
        backend="cohere",
        runtime_loader=_runtime_loader,
        model_loader=lambda *args, **kwargs: (_CutShortEngine(), False, 0.0, 0.0),
        recorder=_immediate_recorder,
    )

    controller.start_session()
    assert controller._session_finished.wait(timeout=3)
    payload = controller.get_session_payload()
    controller.shutdown()

    assert payload["state"] == "idle"
    (item,) = payload["history"]
    assert item["payload"]["device"] == "dgpu"
    assert item["payload"]["metadata"]["backend"] == "cohere"
    assert item["payload"]["metadata"]["truncated"] == "output truncated (status 18)"
    assert any(
        "output truncated (status 18)" in line for line in payload["stderr_tail"]
    )


# F4: after stop reports a timeout, a late result is dropped: no copy, no
# paste, no history, and the state stays in error.
def test_bridge_drops_a_result_that_finishes_after_stop_timed_out(monkeypatch):
    monkeypatch.setattr(
        bridge_module, "capture_sample_rate_for", lambda *args, **kwargs: 16000
    )
    release = threading.Event()
    clipboard = _ClipboardSuccess()
    pastes: list[int] = []

    def slow_transcriber(config, model, audio_data, sample_rate, *, status_stream=None):
        assert release.wait(timeout=3)
        return TranscriptionResult(text="late transcript", device="cpu"), "", 0.0, 0.0

    controller = DictationBridgeController(
        backend="tstt",
        runtime_loader=_make_runtime_loader(clipboard),
        model_loader=_make_model_loader(),
        recorder=_recorder,
        transcriber=slow_transcriber,
        paste_notifier=lambda: pastes.append(1) or True,
        transcript_timeout=0.05,
    )
    controller.start_session()
    _wait_for_state(controller, "recording")

    with pytest.raises(TimeoutError):
        controller.stop_session()
    release.set()
    assert controller._session_finished.wait(timeout=3)
    payload = controller.get_session_payload()
    controller.shutdown()

    assert clipboard.calls == []
    assert pastes == []
    assert payload["history"] == []
    assert payload["state"] == "error"
    assert payload["last_error"] == "Timed out waiting for session to stop"


def _write_silent_wav(path: Path) -> Path:
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16000)
        wav_file.writeframes(b"\0\0" * 1600)
    return path


def _wait_for_pid(marker: Path, timeout: float = 5.0) -> int:
    deadline = time.monotonic() + timeout
    while not marker.exists() or not marker.read_text().strip():
        assert time.monotonic() < deadline, "the CLI never started"
        time.sleep(0.01)
    return int(marker.read_text())


def _process_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


# F5: shutdown (the SIGTERM path of --restart-bridge) ends a running tstt CLI,
# killing it when it ignores SIGTERM, before the restart's SIGKILL would orphan
# it, and the failed inference delivers nothing.
def test_bridge_shutdown_kills_a_running_tstt_child(monkeypatch, tmp_path):
    monkeypatch.setattr(
        bridge_module, "capture_sample_rate_for", lambda *args, **kwargs: 16000
    )
    tstt_module = importlib.import_module("local_ai_dictation.tstt")
    monkeypatch.setattr(tstt_module, "_CLOSE_GRACE_S", 0.3)
    marker = tmp_path / "cli.pid"
    binary = tmp_path / "fake-tstt"
    binary.write_text(
        f"#!/bin/sh\ntrap '' TERM\necho $$ > '{marker}'\nexec sleep 30\n",
        encoding="utf-8",
    )
    binary.chmod(0o755)
    engine = tstt_module.TsttEngine(binary, tmp_path / "model", threads=1)
    wav = _write_silent_wav(tmp_path / "speech.wav")
    clipboard = _ClipboardSuccess()

    def transcriber(config, model, audio_data, sample_rate, *, status_stream=None):
        return model.transcribe([str(wav)])[0], "", 0.0, 0.0

    controller = DictationBridgeController(
        backend="tstt",
        runtime_loader=_make_runtime_loader(clipboard),
        model_loader=lambda *args, **kwargs: (engine, False, 0.0, 0.0),
        recorder=_immediate_recorder,
        transcriber=transcriber,
    )
    controller.start_session()
    pid = _wait_for_pid(marker)

    started = time.monotonic()
    controller.shutdown()

    assert time.monotonic() - started < 2.0
    assert not _process_exists(pid)
    assert controller._session_finished.wait(timeout=2)
    assert clipboard.calls == []
    assert controller.get_session_payload()["state"] == "stopped"


class _BlockedKestrelRuntime:
    """Kestrel runtime whose inference runs until the test releases it."""

    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()
        self.closed: list[str] = []

    def forward(self, *args):
        self.started.set()
        assert self.release.wait(timeout=10)
        return [{"text": "finished"}]

    def shutdown(self) -> None:
        self.closed.append("runtime")


class _BlockedGgufSession(_BlockedKestrelRuntime):
    """transcribe.cpp model and session whose run blocks until released."""

    def run(self, pcm, **options):
        self.started.set()
        assert self.release.wait(timeout=10)
        return type("Result", (), {"text": "finished"})()

    def close(self) -> None:
        self.closed.append("native")


def _blocked_kestrel_engine(blocker):
    return importlib.import_module("local_ai_dictation.model").ParakeetTdtEngine(
        blocker, device="cpu"
    )


def _blocked_gguf_engine(blocker):
    return importlib.import_module("local_ai_dictation.gguf").GgufEngine(
        blocker, blocker, device="cpu"
    )


# F9: SIGTERM shutdown is bounded while an in-process engine (Kestrel or
# transcribe.cpp) is inside a slow inference: it neither waits for the
# inference lock nor frees the engine under it, and the late result is not
# copied, pasted or recorded.
@pytest.mark.parametrize(
    "make_engine",
    [_blocked_kestrel_engine, _blocked_gguf_engine],
    ids=["kestrel", "gguf"],
)
def test_bridge_shutdown_does_not_wait_for_a_native_inference(
    monkeypatch, tmp_path, make_engine
):
    monkeypatch.setattr(
        bridge_module, "capture_sample_rate_for", lambda *args, **kwargs: 16000
    )
    monkeypatch.setattr(bridge_module, "SHUTDOWN_JOIN_S", 0.2)
    blocker = _BlockedGgufSession()
    engine = make_engine(blocker)
    wav = _write_silent_wav(tmp_path / "speech.wav")
    clipboard = _ClipboardSuccess()
    pastes: list[int] = []

    def transcriber(config, model, audio_data, sample_rate, *, status_stream=None):
        return model.transcribe([str(wav)])[0], "", 0.0, 0.0

    controller = DictationBridgeController(
        backend="parakeet",
        runtime_loader=_make_runtime_loader(clipboard),
        model_loader=lambda *args, **kwargs: (engine, False, 0.0, 0.0),
        recorder=_immediate_recorder,
        transcriber=transcriber,
        paste_notifier=lambda: pastes.append(1) or True,
    )
    controller.start_session()
    assert blocker.started.wait(timeout=3)

    shutdown_done = threading.Event()
    threading.Thread(
        target=lambda: (controller.shutdown(), shutdown_done.set()), daemon=True
    ).start()
    try:
        assert shutdown_done.wait(timeout=2), "shutdown waited for the inference"
        assert blocker.closed == []
    finally:
        blocker.release.set()
    assert controller._session_finished.wait(timeout=3)
    payload = controller.get_session_payload()

    assert clipboard.calls == []
    assert pastes == []
    assert payload["history"] == []
    assert payload["state"] == "stopped"


# F4: once stop_session has reported its timeout, a recorder that returns late
# changes nothing: no inference runs, the timeout error stays, nothing is
# delivered, and the next start is accepted. An empty recording after an
# earlier empty one takes the bridge's shorter idle path, so it is covered too.
@pytest.mark.parametrize(
    ("audio", "after_empty_session"),
    [(b"\x00\x10" * 1600, False), (b"", False), (b"", True)],
    ids=["audio", "empty", "empty-after-empty"],
)
def test_bridge_ignores_a_recorder_that_returns_after_stop_timed_out(
    monkeypatch, audio, after_empty_session
):
    monkeypatch.setattr(
        bridge_module, "capture_sample_rate_for", lambda *args, **kwargs: 16000
    )
    entered = threading.Event()
    release = threading.Event()
    transcribed: list[bytes] = []
    clipboard = _ClipboardSuccess()
    pastes: list[int] = []

    recordings: list[int] = []

    def late_recorder(
        config, pyaudio_module, sample_rate=16000, *, stop_requested=None, **kwargs
    ):
        recordings.append(1)
        if after_empty_session and len(recordings) == 1:
            return b""
        entered.set()
        assert release.wait(timeout=5)
        return audio

    def transcriber(config, model, audio_data, sample_rate, *, status_stream=None):
        transcribed.append(audio_data)
        return TranscriptionResult(text="late", device="cpu"), "", 0.0, 0.0

    controller = DictationBridgeController(
        backend="tstt",
        runtime_loader=_make_runtime_loader(clipboard),
        model_loader=_make_model_loader(),
        recorder=late_recorder,
        transcriber=transcriber,
        paste_notifier=lambda: pastes.append(1) or True,
        transcript_timeout=0.05,
    )
    if after_empty_session:
        controller.start_session()
        assert controller._session_finished.wait(timeout=3)
        assert controller.get_session_payload()["state"] == "idle"
    history_before = controller.get_session_payload()["history"]
    controller.start_session()
    assert entered.wait(timeout=3)
    with pytest.raises(TimeoutError):
        controller.stop_session()

    release.set()
    assert controller._session_finished.wait(timeout=3)
    payload = controller.get_session_payload()

    assert payload["state"] == "error"
    assert payload["last_error"] == "Timed out waiting for session to stop"
    assert payload["history"] == history_before
    assert transcribed == []
    assert clipboard.calls == []
    assert pastes == []
    assert controller.start_session()["state"] in {"starting", "recording"}
    controller.shutdown()


# F4: an inference that fails after stop_session reported its timeout does
# not replace the timeout error the client was given.
def test_bridge_keeps_the_timeout_error_when_a_late_inference_fails(monkeypatch):
    monkeypatch.setattr(
        bridge_module, "capture_sample_rate_for", lambda *args, **kwargs: 16000
    )
    release = threading.Event()

    def failing_transcriber(
        config, model, audio_data, sample_rate, *, status_stream=None
    ):
        assert release.wait(timeout=3)
        raise bridge_module.ModelError("MODEL_TRANSCRIBE_FAILED", "tstt timed out")

    controller = DictationBridgeController(
        backend="tstt",
        runtime_loader=_runtime_loader,
        model_loader=_make_model_loader(),
        recorder=_recorder,
        transcriber=failing_transcriber,
        transcript_timeout=0.05,
    )
    controller.start_session()
    _wait_for_state(controller, "recording")
    with pytest.raises(TimeoutError):
        controller.stop_session()

    release.set()
    assert controller._session_finished.wait(timeout=3)
    payload = controller.get_session_payload()
    controller.shutdown()

    assert payload["state"] == "error"
    assert payload["last_error"] == "Timed out waiting for session to stop"
    assert payload["last_error_code"] is None


# F4: tstt's own run timeout fires while the bridge still waits for the stop,
# with 10 s left for capture teardown and WAV preparation, so a hung CLI ends
# as an error the client is told about instead of as an abandoned session.
def test_tstt_run_timeout_ends_inside_the_bridge_stop_wait():
    tstt_module = importlib.import_module("local_ai_dictation.tstt")

    assert tstt_module.RUN_TIMEOUT_S + 10 <= bridge_module.SESSION_STOP_WAIT_S
