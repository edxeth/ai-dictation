"""A dictation is never lost: its audio stays on disk until its text is stored."""

from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import textwrap
import threading
import time
import wave
from pathlib import Path

import pytest

from local_ai_dictation import bridge as bridge_module
from local_ai_dictation.dictation import CaptureInterruptedError
from local_ai_dictation.errors import MODEL_TRANSCRIBE_FAILED, ModelError
from local_ai_dictation.types import TranscriptionResult

SRC = Path(__file__).resolve().parents[1] / "src"
# 0.1 s of a square wave at half of full scale (-6 dBFS).
CHUNK = b"\x00\x40\x00\xc0" * 800


def _recordings() -> list[Path]:
    state = Path(os.environ["XDG_STATE_HOME"])
    return sorted((state / "local-ai-dictation" / "recordings").glob("*"))


def _pcm(path: Path) -> bytes:
    with wave.open(str(path), "rb") as wav_file:
        assert wav_file.getframerate() == 16000
        return wav_file.readframes(wav_file.getnframes())


class _Microphone:
    """Delivers chunks like the real recorder until the stop, and counts them."""

    def __init__(self, *, fail_after: int | None = None) -> None:
        self.captured = bytearray()
        self.fail_after = fail_after

    def __call__(
        self, *_args, stop_requested, status_stream, on_audio_chunk=None, **_kwargs
    ):
        status_stream.write("🎤 Recording...\n")
        self.captured.clear()
        deadline = time.monotonic() + 5
        while not stop_requested() and time.monotonic() < deadline:
            self.captured.extend(CHUNK)
            if on_audio_chunk is not None:
                on_audio_chunk(CHUNK)
            if len(self.captured) == (self.fail_after or -1) * len(CHUNK):
                raise CaptureInterruptedError(
                    "pw-record exited with status 1 during the recording"
                )
            time.sleep(0.005)
        return bytes(self.captured)

    def wait_for_chunks(self, count: int) -> None:
        target = len(self.captured) + count * len(CHUNK)
        deadline = time.monotonic() + 3
        while len(self.captured) < target:
            assert time.monotonic() < deadline, "the microphone stopped"
            time.sleep(0.005)


class _WillowSession:
    def __init__(self, result, *, lost_after: int | None, send_error) -> None:
        self.result = result
        self.lost_after = lost_after
        self.send_error = send_error
        self.audio = bytearray()

    def _lost(self) -> bool:
        return self.lost_after is not None and (
            len(self.audio) >= self.lost_after * len(CHUNK)
        )

    def wait_ready(self) -> None:
        return

    def ended_while_streaming(self) -> bool:
        return self._lost() and self.send_error is None

    def send_audio(self, pcm: bytes) -> None:
        if self._lost() and self.send_error is not None:
            raise self.send_error
        self.audio.extend(pcm)

    def finish(self) -> str:
        if callable(self.result):
            return self.result()
        return self.result

    def cancel(self) -> None:
        return


class _Willow:
    """Gives each session the next result; the first one can be lost early."""

    def __init__(self, *results, lost_after=None, send_error=None) -> None:
        self.results = results
        self.first = {"lost_after": lost_after, "send_error": send_error}
        self.sessions: list[_WillowSession] = []

    def start_streaming(self) -> _WillowSession:
        options = {"lost_after": None, "send_error": None}
        session = _WillowSession(
            self.results[len(self.sessions)],
            **(options if self.sessions else self.first),
        )
        self.sessions.append(session)
        return session


class _Clipboard:
    def __init__(self) -> None:
        self.text = "copied before"

    def copy(self, text: str) -> None:
        self.text = text


class _Bridge:
    def __init__(self, monkeypatch, backend, model, microphone=None, transcriber=None):
        monkeypatch.setattr(
            bridge_module, "WILLOW_STREAMING_RETRY_DELAYS_S", (0.0, 0.0)
        )
        monkeypatch.setattr(
            bridge_module, "has_probable_speech", lambda *_args, **_kwargs: True
        )
        monkeypatch.setattr(
            bridge_module, "capture_sample_rate_for", lambda *_args, **_kwargs: 16000
        )
        self.microphone = microphone or _Microphone()
        self.clipboard = _Clipboard()
        self.pastes: list[str] = []
        self.controller = bridge_module.DictationBridgeController(
            backend=backend,
            runtime_loader=lambda *_args: (
                object(),
                object(),
                self.clipboard,
                object(),
            ),
            model_loader=lambda *_args, **_kwargs: (model, False, 0.0, 0.0),
            recorder=self.microphone,
            transcriber=transcriber,
            paste_notifier=lambda: self.pastes.append(self.clipboard.text) or True,
        )

    def record(self, chunks: int = 3) -> None:
        self.controller.start_session()
        self.microphone.wait_for_chunks(chunks)

    def dictate(self) -> dict:
        self.record()
        return self.controller.stop_session()


@pytest.fixture
def make_bridge(monkeypatch):
    bridges: list[_Bridge] = []

    def make(backend, model=None, **options) -> _Bridge:
        bridges.append(_Bridge(monkeypatch, backend, model or object(), **options))
        return bridges[-1]

    yield make
    for bridge in bridges:
        bridge.controller.shutdown()


def _local_result(text: str, **metadata):
    def transcribe(*_args, **_kwargs):
        return TranscriptionResult(text=text, metadata=metadata), "", 0.0, 0.0

    return transcribe


def _raise(message: str):
    def fail(*_args, **_kwargs):
        raise ModelError(MODEL_TRANSCRIBE_FAILED, message)

    return fail


# Requirement: a bridge that dies while recording leaves audio that the
# retranscribe command (benchmark --fixture) can read, in private files.
def test_a_killed_bridge_leaves_a_recording_that_can_be_transcribed(monkeypatch):
    script = textwrap.dedent(
        """
        import os, signal
        from local_ai_dictation.bridge import DictationBridgeController

        def recorder(*args, on_audio_chunk, status_stream, **kwargs):
            status_stream.write("🎤 Recording...\\n")
            for index in range(10):
                on_audio_chunk(bytes([index, 0]) * 1600)
            os.kill(os.getpid(), signal.SIGKILL)

        controller = DictationBridgeController(
            backend="tstt",
            runtime_loader=lambda *args: (object(),) * 4,
            model_loader=lambda *args, **kwargs: (object(), False, 0.0, 0.0),
            recorder=recorder,
        )
        controller.start_session()
        controller._session_finished.wait(timeout=10)
        """
    )
    killed = subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, "PYTHONPATH": str(SRC)},
        capture_output=True,
        timeout=60,
        check=False,
    )
    assert killed.returncode == -signal.SIGKILL, killed.stderr

    (recording,) = _recordings()
    assert recording.stat().st_mode & 0o777 == 0o600
    assert recording.parent.stat().st_mode & 0o777 == 0o700

    from local_ai_dictation.benchmark import benchmark_fixture
    from local_ai_dictation.willow import WillowEngine, transcribe_wav

    sent: list[bytes] = []
    engine = WillowEngine(access_token="test-token")
    monkeypatch.setattr(
        engine, "transcribe_pcm", lambda pcm: sent.append(pcm) or "recovered"
    )
    report = benchmark_fixture(
        recording,
        runs=1,
        backend="willow",
        load_engine_fn=lambda _config: engine,
        transcribe_wav_fn=transcribe_wav,
    )
    assert report.transcript == "recovered"
    assert sent == [b"".join(bytes([index, 0]) * 1600 for index in range(10))]


# Requirement: the audio goes only once its text is stored or the app itself
# found silence. After any other end it stays, and the error says where.
@pytest.mark.parametrize(
    ("transcriber", "state", "error"),
    [
        pytest.param(_local_result("words"), "idle", None, id="text"),
        pytest.param(
            _local_result("", silence_filtered=True), "idle", None, id="silence"
        ),
        pytest.param(_local_result(" "), "error", "tstt returned no text", id="blank"),
        pytest.param(_raise("out of memory"), "error", "out of memory", id="failure"),
    ],
)
def test_the_recording_is_deleted_only_when_nothing_is_lost(
    make_bridge, transcriber, state, error
):
    bridge = make_bridge("tstt", transcriber=transcriber)

    payload = bridge.dictate()

    assert payload["state"] == state
    if error is None:
        assert _recordings() == []
    else:
        (recording,) = _recordings()
        assert payload["last_error"] == (
            f"MODEL_TRANSCRIBE_FAILED: {error}. Recording kept: {recording}"
        )
        assert _pcm(recording) == bridge.microphone.captured
        assert bridge.clipboard.text == "copied before"


def test_a_capture_failure_keeps_the_audio_from_before_it(make_bridge):
    bridge = make_bridge("tstt", microphone=_Microphone(fail_after=4))

    bridge.controller.start_session()
    assert bridge.controller._session_finished.wait(timeout=3)

    (recording,) = _recordings()
    assert _pcm(recording) == CHUNK * 4
    error = bridge.controller.get_session_payload()["last_error"]
    assert "pw-record exited with status 1" in error
    assert str(recording) in error


def test_a_shutdown_while_recording_keeps_the_audio(make_bridge):
    bridge = make_bridge("willow", _Willow("never asked"))
    bridge.record()

    bridge.controller.shutdown()

    (recording,) = _recordings()
    assert _pcm(recording) == bridge.microphone.captured


# Requirement: a blank Willow result is a failure. The bridge retries from the
# captured audio, delivers text when a retry brings it, and copies no blank.
@pytest.mark.parametrize("results", [("", " ", "kept the words"), ("", "", "")])
def test_a_blank_willow_result_is_retried_from_the_captured_audio(make_bridge, results):
    willow = _Willow(*results)
    bridge = make_bridge("willow", willow)

    payload = bridge.dictate()

    assert [bytes(session.audio) for session in willow.sessions] == (
        [bytes(bridge.microphone.captured)] * 3
    )
    if results[-1]:
        assert payload["state"] == "idle"
        assert bridge.pastes == ["kept the words"]
        assert _recordings() == []
    else:
        (recording,) = _recordings()
        assert payload["state"] == "error"
        assert "Willow returned no text" in payload["last_error"]
        assert str(recording) in payload["last_error"]
        assert payload["history"] == []
        assert bridge.clipboard.text == "copied before"
        assert bridge.pastes == []


# Requirement: when the live session is lost, the microphone stays on until the
# user stops, and only the text of the whole recording is delivered. Once the
# recording stopped here, and audio that Willow refused ended it with an error.
@pytest.mark.parametrize(
    "send_error",
    [None, ModelError(MODEL_TRANSCRIBE_FAILED, "Timed out queueing Willow audio")],
    ids=["session-ended", "audio-refused"],
)
def test_recording_continues_after_willow_loses_the_live_session(
    make_bridge, send_error
):
    willow = _Willow("partial", "the whole text", lost_after=2, send_error=send_error)
    bridge = make_bridge("willow", willow)

    bridge.record(chunks=10)
    assert bridge.controller.get_session_payload()["state"] == "recording"
    payload = bridge.controller.stop_session()

    assert payload["state"] == "idle"
    assert bridge.pastes == ["the whole text"]
    assert [item["payload"]["transcript"] for item in payload["history"]] == [
        "the whole text"
    ]
    assert len(willow.sessions[0].audio) == 2 * len(CHUNK)
    assert willow.sessions[1].audio == bridge.microphone.captured


# Requirement: a disk failure is visible but does not stop the dictation, and
# an error then says how much of the audio was saved.
def test_a_full_disk_does_not_stop_the_dictation(make_bridge, monkeypatch):
    real_fdopen = os.fdopen

    class FullDisk:
        def __init__(self, handle) -> None:
            self._handle = handle
            self._flushes = 0

        def flush(self) -> None:
            self._flushes += 1
            if self._flushes > 2:
                raise OSError(28, "No space left on device")
            self._handle.flush()

        def __getattr__(self, name):
            return getattr(self._handle, name)

    monkeypatch.setattr(
        os, "fdopen", lambda fd, mode="r": FullDisk(real_fdopen(fd, mode))
    )
    bridge = make_bridge("willow", _Willow("words", "", "", ""))

    delivered = bridge.dictate()
    assert delivered["last_transcript"]["transcript"] == "words"
    assert any("No space left on device" in line for line in delivered["stderr_tail"])
    assert _recordings() == []

    failed = bridge.dictate()
    (recording,) = _recordings()
    assert f"Recording partly kept: {recording}" in failed["last_error"]
    assert _pcm(recording).startswith(CHUNK * 2)


def test_an_unusable_recordings_directory_does_not_stop_the_dictation(make_bridge):
    blocker = Path(os.environ["XDG_STATE_HOME"]) / "local-ai-dictation"
    blocker.write_text("a file where the directory belongs")
    bridge = make_bridge("tstt", transcriber=_raise("out of memory"))

    payload = bridge.dictate()

    assert "out of memory. Recording not saved: " in payload["last_error"]


# Requirement: only the 20 newest kept recordings stay, and the active one is
# never deleted, also when the clock went back and every other file is newer.
def test_old_recordings_are_deleted_but_never_the_active_one(make_bridge):
    directory = Path(os.environ["XDG_STATE_HOME"]) / "local-ai-dictation/recordings"
    directory.mkdir(parents=True)
    tomorrow = time.time() + 86400
    old = [directory / f"dictation-old-{index:02}.wav" for index in range(25)]
    for index, path in enumerate(old):
        path.write_bytes(b"")
        os.utime(path, (tomorrow + index, tomorrow + index))
    bridge = make_bridge("tstt", transcriber=_raise("out of memory"))

    bridge.record()
    (active,) = set(_recordings()) - set(old)
    bridge.controller.stop_session()

    assert set(_recordings()) == {active, *old[-19:]}


# Requirement: one log line per session with time, audio length and level,
# backend, outcome and attempts, and never the transcript.
@pytest.mark.parametrize(
    ("results", "outcome", "attempts"),
    [(("secret words",), "text", 1), (("", "", ""), "empty_result", 3)],
)
def test_each_session_logs_its_audio_and_outcome(
    make_bridge, capsys, results, outcome, attempts
):
    bridge = make_bridge("willow", _Willow(*results))

    bridge.dictate()

    log = capsys.readouterr().out
    (line,) = [line for line in log.splitlines() if "Session result" in line]
    seconds = len(bridge.microphone.captured) / 32000
    assert re.search(r"time=\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d\d:\d\d ", line)
    assert (
        f"backend=willow audio_s={seconds:.1f} rms_dbfs=-6.0 peak_dbfs=-6.0 "
        f"outcome={outcome} attempts={attempts}"
    ) in line
    assert "secret words" not in log


# A long recording needs more time to be sent again than the usual stop wait,
# so the stop waits for it instead of abandoning the session.
def test_stop_waits_for_a_long_recording_to_be_sent_again(make_bridge, monkeypatch):
    monkeypatch.setattr(bridge_module, "SESSION_STOP_WAIT_S", 0.1)
    replayed = threading.Event()

    def slow_replay() -> str:
        replayed.wait(timeout=1.5)
        return "the whole text"

    bridge = make_bridge("willow", _Willow("partial", slow_replay, lost_after=1))
    # 20 s of audio allow 2 s more.
    bridge.record(chunks=200)

    assert bridge.controller.stop_session()["last_transcript"]["transcript"] == (
        "the whole text"
    )
