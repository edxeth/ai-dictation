"""A dictation is never lost: its audio stays on disk until its text is stored."""

from __future__ import annotations

import os
import re
import signal
import socket as socket_module
import subprocess
import sys
import textwrap
import threading
import time
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest
from websockets.sync.server import serve

from local_ai_dictation import bridge as bridge_module
from local_ai_dictation import desktop
from local_ai_dictation import recordings as recordings_module
from local_ai_dictation import willow as willow_module
from local_ai_dictation.dictation import CaptureInterruptedError
from local_ai_dictation.errors import MODEL_TRANSCRIBE_FAILED, ModelError
from local_ai_dictation.types import DictationConfig, TranscriptionResult

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
# 0.1 s of a square wave at half of full scale (-6 dBFS).
CHUNK = b"\x00\x40\x00\xc0" * 800


def _recordings(group: str = ".") -> list[Path]:
    """The unresolved recordings, or those in the group's subdirectory."""
    directory = Path(os.environ["TMPDIR"]) / f"local-ai-dictation-{os.getuid()}" / group
    return sorted(path for path in directory.glob("*") if path.is_file())


def _within(seconds: float, call):
    """Return what the call returns; fail when it takes longer."""
    results = []
    thread = threading.Thread(target=lambda: results.append(call()), daemon=True)
    thread.start()
    thread.join(timeout=seconds)
    assert results, f"no answer within {seconds} s"
    return results[0]


def _pcm(path: Path) -> bytes:
    with wave.open(str(path), "rb") as wav_file:
        assert wav_file.getframerate() == 16000
        return wav_file.readframes(wav_file.getnframes())


class _Microphone:
    """Delivers chunks like the real recorder until the stop, and counts them."""

    def __init__(
        self,
        *,
        fail_after: int | None = None,
        silent_after: int | None = None,
        chunk: bytes = CHUNK,
    ) -> None:
        self.silent_after = silent_after
        self.captured = bytearray()
        self.fail_after = fail_after
        self.chunk = chunk

    def __call__(
        self, *_args, stop_requested, status_stream, on_audio_chunk=None, **_kwargs
    ):
        status_stream.write("🎤 Recording...\n")
        self.captured.clear()
        deadline = time.monotonic() + 5
        while not stop_requested() and time.monotonic() < deadline:
            if len(self.captured) == (self.silent_after or -1) * len(self.chunk):
                time.sleep(0.005)
                continue
            self.captured.extend(self.chunk)
            if on_audio_chunk is not None:
                on_audio_chunk(self.chunk)
            if len(self.captured) == (self.fail_after or -1) * len(self.chunk):
                raise CaptureInterruptedError(
                    "pw-record exited with status 1 during the recording"
                )
            time.sleep(0.005)
        return bytes(self.captured)

    def wait_for_chunks(self, count: int) -> None:
        target = len(self.captured) + count * len(self.chunk)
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


class _WillowServer:
    """A local Willow that answers every session with the given actions.

    `first` tells how the first session goes wrong: "stalls" stops reading after
    the handshake, "closes" ends it there. The other options describe every
    session: the time before the handshake, a pause in reading after the first
    second of audio, and how much audio may wait while the server transcribes at
    `max_speed`. Like Willow, it silently ignores the audio after more.
    """

    def __init__(
        self,
        actions,
        *,
        first: str | None = None,
        handshake_s: float = 0.0,
        pause_s: float = 0.0,
        max_speed: float = 9.0,
        max_ahead_s: float = float("inf"),
    ) -> None:
        self.actions = actions
        self.first = first
        self.handshake_s = handshake_s
        self.pause_s = pause_s
        self.max_speed = max_speed
        self.max_ahead_s = max_ahead_s
        # The audio that each session took into account.
        self.audio: list[bytearray] = []
        self.closing = threading.Event()
        self.server = serve(self._handle, "127.0.0.1", 0, max_size=None)
        # Small, so that a stalled connection fills up soon.
        self.server.socket.setsockopt(
            socket_module.SOL_SOCKET, socket_module.SO_RCVBUF, 8192
        )
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def engine(self) -> willow_module.WillowEngine:
        port = self.server.socket.getsockname()[1]
        return willow_module.WillowEngine(
            access_token="test-token", endpoint=f"ws://127.0.0.1:{port}/transcribe"
        )

    def close(self) -> None:
        self.closing.set()
        self.server.shutdown()

    def _handle(self, socket) -> None:
        incoming = willow_module.WillowProtocol()
        outgoing = willow_module.WillowProtocol()
        received = bytearray()
        self.audio.append(received)
        index = len(self.audio) - 1

        def receive():
            envelope = incoming.accept(socket.recv())
            return envelope["d"]["key"], envelope["d"]["data"]

        assert receive()[0] == "health_packet"
        self.closing.wait(timeout=self.handshake_s)
        socket.send(outgoing.encode("health_packet", {})[0])
        while receive()[0] != "press_enter_enabled":
            pass
        if index == 0 and self.first == "stalls":
            self.closing.wait(timeout=60)
        if index == 0 and self.first is not None:
            return
        arrived, ahead_s, overrun, pause_s = 0, 0.0, False, self.pause_s
        transcribed_at = time.monotonic()
        while True:
            key, data = receive()
            if key == "flush_packet":
                break
            arrived += len(data)
            now = time.monotonic()
            ahead_s = max(0.0, ahead_s - (now - transcribed_at) * self.max_speed)
            ahead_s += len(data) / 32000
            transcribed_at = now
            overrun = overrun or ahead_s > self.max_ahead_s
            if not overrun:
                received.extend(data)
            if arrived > 32000 and pause_s:
                self.closing.wait(timeout=pause_s)
                pause_s = 0.0
        socket.send(outgoing.encode("result_actions", self.actions)[0])
        socket.close(code=1000, reason="Session complete")


@pytest.fixture
def make_willow_server():
    servers: list[_WillowServer] = []

    def make(actions, **options) -> _WillowServer:
        servers.append(_WillowServer(actions, **options))
        return servers[-1]

    yield make
    for server in servers:
        server.close()


@pytest.fixture
def disk(monkeypatch):
    """Set while the disk works; clear it to block every write of a recording."""
    working = threading.Event()
    working.set()
    real_fdopen = os.fdopen

    class File:
        def __init__(self, handle) -> None:
            self._handle = handle

        def flush(self) -> None:
            working.wait(timeout=30)
            self._handle.flush()

        def __getattr__(self, name):
            return getattr(self._handle, name)

    monkeypatch.setattr(os, "fdopen", lambda fd, mode="r": File(real_fdopen(fd, mode)))
    yield working
    working.set()


def _with_silero(monkeypatch, server, scores):
    """Stand in for the native detector, one probability per 32 ms of audio."""
    scores = iter(scores)

    def score():
        value = next(scores)
        if isinstance(value, Exception):
            raise value
        return SimpleNamespace(probs=(value,))

    session = SimpleNamespace(
        stream_feed=lambda pcm: (
            score() if len(pcm) == 512 else SimpleNamespace(probs=())
        ),
        stream_flush=score,
        close=lambda: None,
    )
    model = SimpleNamespace(vad_session=lambda **kwargs: session)
    monkeypatch.setattr(willow_module, "load_silero", lambda: model)
    monkeypatch.setenv("WILLOW_ACCESS_TOKEN", "test-token")
    port = server.server.socket.getsockname()[1]
    monkeypatch.setenv("WILLOW_TRANSCRIBE_URL", f"ws://127.0.0.1:{port}/transcribe")
    return willow_module.load_engine(DictationConfig(backend="willow"))


def test_willow_trims_only_the_final_quiet_on_whole_recordings(
    monkeypatch, make_willow_server
):
    server = make_willow_server([{"type": "paste", "text": "Good. Thank you."}])
    # A pause longer than the holdback, more speech, then room noise.
    pcm = CHUNK[:1024] + bytes(70 * 1024) + CHUNK[:1024] + bytes(10 * 1024 + 30)
    engine = _with_silero(
        monkeypatch, server, [0.9] + [0.01] * 70 + [0.8] + [0.01] * 11
    )

    assert engine.transcribe_pcm(pcm) == "Good. Thank you."
    assert server.audio == [pcm[: 72 * 1024 + 80 * 32]]


@pytest.mark.parametrize(
    ("scores", "text"),
    [
        ([0.9] + [0.01] * 4, "Thanks!"),  # short pause
        ([0.9] + [0.01] * 6 + [0.2], "Thank you."),  # uncertain partial frame
        ([0.01] * 7, "Please keep this. Thanks!"),
        ([0.9, 0.01, RuntimeError("detector offline")], "Thank you."),
    ],
)
def test_willow_preserves_possible_speech_and_unrelated_text(
    monkeypatch, make_willow_server, scores, text
):
    server = make_willow_server([{"type": "paste", "text": text}])
    engine = _with_silero(monkeypatch, server, scores)
    pcm = CHUNK[:1024] * (len(scores) - 1) + CHUNK[:420]

    assert engine.transcribe_pcm(pcm) == text
    assert server.audio == [pcm]


def test_filtered_willow_file_is_marked_as_silence(
    monkeypatch, make_willow_server, tmp_path
):
    server = make_willow_server([{"type": "paste", "text": "Thank you."}])
    engine = _with_silero(monkeypatch, server, [0.01] * 100)
    path = tmp_path / "noise.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(CHUNK)

    for result in (
        engine.transcribe([str(path)])[0],
        willow_module.transcribe_wav(engine, path),
    ):
        assert result.text == ""
        assert result.metadata["silence_filtered"] is True


@pytest.mark.parametrize("text", [" Thank you. ", "THANKS!"])
def test_willow_suppresses_only_a_standalone_closing_on_noise(
    monkeypatch, make_bridge, make_willow_server, text
):
    server = make_willow_server([{"type": "paste", "text": text}])
    engine = _with_silero(monkeypatch, server, [0.01] * 1000)
    bridge = make_bridge("willow", engine)

    payload = bridge.dictate()

    assert payload["state"] == "idle"
    assert bridge.pastes == []
    assert bridge.clipboard.text == "copied before"
    (recording,) = _recordings("blank")
    assert _pcm(recording) == bridge.microphone.captured


# Requirement: a bridge that dies while recording leaves audio that the
# retranscribe command (benchmark --fixture) can read, in private files.
def test_a_killed_bridge_leaves_a_recording_that_can_be_transcribed(monkeypatch):
    script = textwrap.dedent(
        """
        import os, signal, time
        from pathlib import Path
        from local_ai_dictation.bridge import DictationBridgeController

        def recorder(*args, on_audio_chunk, status_stream, **kwargs):
            status_stream.write("🎤 Recording...\\n")
            for index in range(10):
                on_audio_chunk(bytes([index, 0]) * 1600)
            # Another thread saves the audio; a WAV header is 44 bytes.
            folder = Path(os.environ["TMPDIR"])
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline and [
                path.stat().st_size for path in folder.rglob("*.wav")
            ] != [44 + 32000]:
                time.sleep(0.01)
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


# Requirement: the audio goes only when the app itself found silence. The audio
# of delivered text stays, because text can miss a part that nobody notices. A
# blank result and other failures stay in groups of their own, and the error
# says where.
@pytest.mark.parametrize(
    ("transcriber", "group", "error"),
    [
        pytest.param(_local_result("words"), "delivered", None, id="text"),
        pytest.param(
            _local_result("", silence_filtered=True), None, None, id="silence"
        ),
        pytest.param(_local_result(" "), "blank", "tstt returned no text", id="blank"),
        pytest.param(_raise("out of memory"), ".", "out of memory", id="failure"),
    ],
)
def test_the_recording_is_deleted_only_when_it_is_silent(
    make_bridge, transcriber, group, error
):
    bridge = make_bridge("tstt", transcriber=transcriber)

    payload = bridge.dictate()

    kept = {name: _recordings(name) for name in (".", "blank", "delivered")}
    if group is not None:
        (recording,) = kept.pop(group)
        assert _pcm(recording) == bridge.microphone.captured
        assert recording.stat().st_mode & 0o777 == 0o600
        assert recording.parent.stat().st_mode & 0o777 == 0o700
    assert not any(kept.values())
    if error is None:
        assert payload["state"] == "idle"
        assert "warning" not in payload["last_transcript"].get("metadata", {})
    else:
        assert payload["state"] == "error"
        assert payload["last_error"] == (
            f"MODEL_TRANSCRIBE_FAILED: {error}. Recording kept: {recording}"
        )
        assert bridge.clipboard.text == "copied before"


# Requirement: text that the app itself knows is incomplete is delivered, but
# its recording counts as unresolved, and the user learns that and the path.
def test_text_that_was_cut_off_keeps_the_recording_as_unresolved(make_bridge):
    bridge = make_bridge(
        "tstt", transcriber=_local_result("the start", truncated="token limit")
    )

    payload = bridge.dictate()

    (recording,) = _recordings()
    assert payload["state"] == "idle"
    assert bridge.pastes == ["the start"]
    assert payload["last_transcript"]["metadata"]["warning"] == (
        f"The text was cut off, so the end may be missing. Recording kept: {recording}"
    )


# A result action that the app cannot read once vanished without a trace:
# paste, insert, paste gave 'A C' for 'A B C'.
@pytest.mark.parametrize(
    ("action", "logged"),
    [
        ({"type": "insert", "text": "secret B "}, "insert:9 (skipped)"),
        ({"type": "paste", "content": "secret B "}, "paste:no text (skipped)"),
        ("secret B ", "unknown:no text (skipped)"),
        ({"type": "secret words", "text": "B"}, "unknown:1 (skipped)"),
    ],
)
def test_a_willow_result_with_an_unreadable_part_is_reported(
    make_bridge, make_willow_server, capsys, action, logged
):
    server = make_willow_server(
        [
            {"type": "paste", "text": "secret A "},
            action,
            {"type": "paste", "text": "secret C"},
        ]
    )
    bridge = make_bridge("willow", server.engine())

    payload = bridge.dictate()

    (recording,) = _recordings()
    assert bridge.pastes == ["secret A secret C"]
    warning = payload["last_transcript"]["metadata"]["warning"]
    assert "text may be missing" in warning
    assert str(recording) in warning
    log = capsys.readouterr().out
    assert f"Willow result: paste:9, {logged}, paste:8" in log
    assert "secret" not in log


# Such a result is a failure to investigate, not noise that gave no text.
def test_a_willow_result_with_only_unreadable_parts_is_a_failure(
    make_bridge, make_willow_server
):
    server = make_willow_server([{"type": "insert", "text": "words"}])
    bridge = make_bridge("willow", server.engine())

    payload = bridge.dictate()

    (recording,) = _recordings()
    assert payload["state"] == "error"
    assert "could not be read" in payload["last_error"]
    assert str(recording) in payload["last_error"]
    assert len(server.audio) == 1  # Asking again would give the same answer.


# Requirement: 20 delivered recordings, 20 blank results (often noise) and 20
# other failures stay, and none of these groups can push out another.
@pytest.mark.parametrize(
    ("transcriber", "group"),
    [
        (_local_result("words"), "delivered"),
        (_local_result(""), "blank"),
        (_raise("out of memory"), "."),
    ],
)
def test_each_group_of_recordings_keeps_its_own_newest(make_bridge, transcriber, group):
    directory = Path(os.environ["TMPDIR"]) / f"local-ai-dictation-{os.getuid()}"
    yesterday = time.time() - 86400
    old = {}
    for name in (".", "blank", "delivered"):
        (directory / name).mkdir(parents=True, exist_ok=True)
        old[name] = [
            directory / name / f"dictation-old-{index:02}.wav" for index in range(20)
        ]
        for index, path in enumerate(old[name]):
            path.write_bytes(b"")
            os.utime(path, (yesterday + index, yesterday + index))
    bridge = make_bridge("tstt", transcriber=transcriber)

    bridge.dictate()

    for name, paths in old.items():
        if name == group:
            assert len(_recordings(name)) == 20
            assert set(paths) - set(_recordings(name)) == {paths[0]}
        else:
            assert _recordings(name) == paths


def test_a_capture_failure_keeps_the_audio_from_before_it(make_bridge):
    bridge = make_bridge("tstt", microphone=_Microphone(fail_after=4))

    bridge.controller.start_session()
    assert bridge.controller._session_finished.wait(timeout=3)

    (recording,) = _recordings()
    assert _pcm(recording) == CHUNK * 4
    error = bridge.controller.get_session_payload()["last_error"]
    assert "pw-record exited with status 1" in error
    assert str(recording) in error


# The press that was meant to stop a dictation whose capture had died started a
# new recording and cleared the error, so nobody learned of the failure.
def test_the_press_after_a_capture_failure_shows_it_and_the_next_one_records(
    make_bridge,
):
    bridge = make_bridge("tstt", microphone=_Microphone(fail_after=4))
    bridge.controller.start_session()
    assert bridge.controller._session_finished.wait(timeout=3)
    (recording,) = _recordings()

    shown = bridge.controller.toggle_session()

    assert shown["state"] == "error"
    assert "pw-record exited with status 1" in shown["last_error"]
    assert str(recording) in shown["last_error"]
    assert _recordings() == [recording]
    assert bridge.controller.toggle_session()["state"] == "starting"


def test_the_press_after_a_reported_failure_records(make_bridge):
    bridge = make_bridge("tstt", transcriber=_raise("out of memory"))
    assert bridge.dictate()["state"] == "error"

    assert bridge.controller.toggle_session()["state"] == "starting"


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
        assert _recordings("blank") == []
    else:
        (recording,) = _recordings("blank")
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


# Requirement: a connection that stops moving data without closing must not
# hang the stop. All the audio goes to a new session, as after a close.
def test_the_stop_replaces_a_stalled_connection(
    make_bridge, make_willow_server, monkeypatch
):
    monkeypatch.setattr(willow_module, "AUDIO_QUEUE_MAX_CHUNKS", 4)
    monkeypatch.setattr(willow_module, "AUDIO_QUEUE_PUT_TIMEOUT", 0.2)
    # This test is about the stall; pacing would only make it slow.
    monkeypatch.setattr(willow_module, "MAX_SEND_SPEED", 10_000, raising=False)
    server = make_willow_server(
        [{"type": "paste", "text": "the whole text"}], first="stalls"
    )
    # 8 s of noise per chunk, to fill the buffers of the connection soon; it
    # compresses anything simpler.
    microphone = _Microphone(chunk=os.urandom(256_000))
    bridge = make_bridge("willow", server.engine(), microphone=microphone)
    bridge.controller.start_session()
    deadline = time.monotonic() + 10
    while not any(
        "stopped taking audio" in line
        for line in bridge.controller.get_session_payload()["stderr_tail"]
    ):
        assert time.monotonic() < deadline, "the connection never stalled"
        time.sleep(0.01)
    assert bridge.controller.get_session_payload()["state"] == "recording"

    try:
        payload = _within(15, bridge.controller.stop_session)
    finally:
        server.closing.set()

    assert payload["last_error"] is None
    assert bridge.pastes == ["the whole text"]
    assert server.audio[1] == bridge.microphone.captured


# Willow silently returned text for only the start of the audio, or closed the
# session, when audio arrived much faster than it could transcribe: 8 times real
# time worked, 16 times did not. The limits on the wait must allow for that
# pace, however long the recording is.
def test_a_long_recording_is_sent_again_no_faster_than_willow_accepts(
    make_bridge, make_willow_server, monkeypatch
):
    monkeypatch.setattr(bridge_module, "WILLOW_FINALIZE_DEADLINE_S", 0.5)
    monkeypatch.setattr(bridge_module, "SESSION_STOP_WAIT_S", 0.5)
    server = make_willow_server(
        [{"type": "paste", "text": "the whole text"}], first="closes", max_ahead_s=3
    )
    microphone = _Microphone(silent_after=20, chunk=CHUNK * 10)
    bridge = make_bridge("willow", server.engine(), microphone=microphone)
    bridge.controller._transcript_timeout = 0.5
    bridge.record(chunks=20)

    payload = bridge.controller.stop_session()

    assert payload["last_error"] is None
    assert bridge.pastes == ["the whole text"]
    assert server.audio[1] == bridge.microphone.captured


# The same limit holds for audio that queued up for any other reason. A burst of
# 30 s worked with Willow, so what the network holds back must stay below that.
@pytest.mark.parametrize(
    "conditions",
    [
        pytest.param({"handshake_s": 0.5, "max_ahead_s": 3}, id="slow-handshake"),
        pytest.param({"pause_s": 4.0, "max_ahead_s": 15}, id="network-stall"),
    ],
)
def test_queued_audio_reaches_willow_no_faster_than_it_accepts(
    make_willow_server, conditions
):
    server = make_willow_server([{"type": "paste", "text": "words"}], **conditions)
    # Noise, because the connection compresses anything simpler.
    second = os.urandom(32_000)
    seconds = 32 if "pause_s" in conditions else 16
    session = server.engine().start_streaming()

    for _ in range(seconds):
        session.send_audio(second)

    assert session.finish() == "words"
    assert server.audio[0] == second * seconds


# Sending a long recording again takes longer than a client waits for one
# answer. A client must not report a failure while the bridge still transcribes,
# and must report the failure that comes in the end.
@pytest.mark.parametrize("failure", [None, "Willow returned no text"])
@pytest.mark.parametrize("client", ["hotkey", "command"])
def test_clients_wait_while_the_bridge_transcribes(
    make_bridge, tmp_path, monkeypatch, capsys, client, failure
):
    def transcriber(*_args, **_kwargs):
        time.sleep(2.5)
        if failure is not None:
            raise ModelError(MODEL_TRANSCRIBE_FAILED, failure)
        return TranscriptionResult(text="words"), "", 0.0, 0.0

    bridge = make_bridge("tstt", transcriber=transcriber)
    server = bridge_module.make_bridge_server(
        "127.0.0.1", 0, controller=bridge.controller
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    notifications = tmp_path / "notifications"
    notifications.touch()
    notify_send = tmp_path / "notify-send"
    notify_send.write_text(f'#!/bin/bash\necho "$*" >> {notifications}\n')
    notify_send.chmod(0o755)
    monkeypatch.setattr(desktop, "BRIDGE_TOGGLE_TIMEOUT_S", 1.0)

    def press_hotkey() -> tuple[bool, str]:
        script = ROOT / "integrations/hyprland/local-ai-dictation-toggle.sh"
        pressed = subprocess.run(
            ["/bin/bash", str(script)],
            env={
                **os.environ,
                "PATH": f"{tmp_path}:/bin",
                "LOCAL_AI_DICTATION_BRIDGE_URL": f"http://127.0.0.1:{port}",
                "LOCAL_AI_DICTATION_BRIDGE_LAUNCHER": str(tmp_path / "missing"),
                "LOCAL_AI_DICTATION_TOGGLE_CURL_MAX_TIME": "1",
            },
            capture_output=True,
            timeout=20,
            check=False,
        )
        return pressed.returncode == 0, notifications.read_text()

    def run_command() -> tuple[bool, str]:
        try:
            desktop.run_bridge_toggle_command(
                SimpleNamespace(host="127.0.0.1", port=port)
            )
        except desktop.DesktopAppError as exc:
            return False, str(exc)
        return True, ""

    bridge.record()
    try:
        succeeded, message = press_hotkey() if client == "hotkey" else run_command()
    finally:
        server.shutdown()
        server.server_close()

    assert succeeded == (failure is None)
    if failure is None:
        assert message == ""
        assert bridge.pastes == ["words"]
    else:
        assert failure in message
        assert str(_recordings()[0]) in message


# A retry that cannot finish in time would only delay the error.
def test_no_retry_starts_when_its_replay_does_not_fit(make_bridge, monkeypatch):
    # 8 s of audio: a replay takes 1 s, and the deadline is 0.6 s + 3 * 1 s.
    monkeypatch.setattr(bridge_module, "WILLOW_FINALIZE_DEADLINE_S", 0.6)
    monkeypatch.setattr(bridge_module, "WILLOW_REPLAY_MARGIN_S", 0.6, raising=False)

    def slow_blank() -> str:
        time.sleep(1.2)
        return ""

    willow = _Willow(slow_blank, slow_blank, slow_blank)
    microphone = _Microphone(silent_after=8, chunk=CHUNK * 10)
    bridge = make_bridge("willow", willow, microphone=microphone)
    bridge.record(chunks=8)

    payload = bridge.controller.stop_session()

    assert len(willow.sessions) == 2
    assert "Willow returned no text" in payload["last_error"]
    assert str(_recordings("blank")[0]) in payload["last_error"]


# Requirement: a slow disk blocks neither the capture nor the audio's way to
# the backend, and loses nothing when it recovers.
def test_a_disk_stall_while_recording_loses_nothing(make_bridge, disk):
    bridge = make_bridge("tstt", transcriber=_local_result("words"))
    bridge.record()

    disk.clear()
    bridge.microphone.wait_for_chunks(20)
    disk.set()
    payload = bridge.controller.stop_session()

    (recording,) = _recordings("delivered")
    assert _pcm(recording) == bridge.microphone.captured
    assert "warning" not in payload["last_transcript"].get("metadata", {})


# Requirement: a disk that never answers cannot hold up the stop, and the user
# learns that the audio is not safe, with the text or with the error.
@pytest.mark.parametrize("fails", [False, True])
def test_a_stuck_disk_does_not_hang_the_stop(make_bridge, disk, monkeypatch, fails):
    release = threading.Event()

    def transcriber(*_args, **_kwargs):
        if fails:
            release.wait(timeout=20)
        return TranscriptionResult(text="words"), "", 0.0, 0.0

    monkeypatch.setattr(bridge_module, "SESSION_STOP_WAIT_S", 0.5)
    bridge = make_bridge("tstt", transcriber=transcriber)
    bridge.record()
    disk.clear()
    bridge.microphone.wait_for_chunks(3)

    def stop():
        try:
            return bridge.controller.stop_session()
        except TimeoutError as exc:
            return exc

    try:
        answer = _within(6, stop)
    finally:
        release.set()

    if fails:
        assert "Timed out waiting for session to stop" in str(answer)
        message = str(answer)
    else:
        assert bridge.pastes == ["words"]
        message = answer["last_transcript"]["metadata"]["warning"]
    assert "Recording may be incomplete" in message
    assert "the disk did not finish in time" in message


# Requirement: audio that waits for the disk uses bounded memory. Past the
# limit the saving ends, the user is told, and the start of the audio is kept.
def test_audio_waiting_for_a_stuck_disk_is_bounded(make_bridge, disk, monkeypatch):
    monkeypatch.setattr(recordings_module, "MAX_UNSAVED_S", 1, raising=False)
    bridge = make_bridge("tstt", transcriber=_local_result("words"))
    bridge.record()

    disk.clear()
    bridge.microphone.wait_for_chunks(30)
    disk.set()
    bridge.microphone.wait_for_chunks(20)
    payload = bridge.controller.stop_session()

    (recording,) = _recordings("delivered")
    saved = _pcm(recording)
    assert bridge.microphone.captured.startswith(saved)
    assert len(saved) < len(bridge.microphone.captured) - 30 * len(CHUNK)
    reports = [line for line in payload["stderr_tail"] if "Could not save" in line]
    assert len(reports) == 1
    assert "the disk is too slow" in reports[0]
    assert (
        f"Recording partly kept: {recording}"
        in (payload["last_transcript"]["metadata"]["warning"])
    )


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
    warning = delivered["last_transcript"]["metadata"]["warning"]
    (copy,) = _recordings("delivered")
    assert f"Recording partly kept: {copy}" in warning

    failed = bridge.dictate()
    (recording,) = _recordings("blank")
    assert f"Recording partly kept: {recording}" in failed["last_error"]
    assert _pcm(recording).startswith(CHUNK * 2)


def test_an_unusable_recordings_directory_does_not_stop_the_dictation(make_bridge):
    blocker = Path(os.environ["TMPDIR"]) / f"local-ai-dictation-{os.getuid()}"
    blocker.write_text("a file where the directory belongs")
    bridge = make_bridge("tstt", transcriber=_raise("out of memory"))

    payload = bridge.dictate()

    assert "out of memory. Recording not saved: " in payload["last_error"]


# Requirement: only the 20 newest kept recordings stay, and the active one is
# never deleted, also when the clock went back and every other file is newer.
def test_old_recordings_are_deleted_but_never_the_active_one(make_bridge):
    directory = Path(os.environ["TMPDIR"]) / f"local-ai-dictation-{os.getuid()}"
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


# Requirement: recordings have no length limit, so a local model that needs
# longer than the usual stop wait for a long recording still delivers its text.
def test_stop_waits_for_a_local_model_to_transcribe_a_long_recording(
    make_bridge, monkeypatch
):
    monkeypatch.setattr(bridge_module, "SESSION_STOP_WAIT_S", 0.1)
    finished = _local_result("the whole text")

    def slow_transcriber(*args, **kwargs):
        time.sleep(1.5)
        return finished(*args, **kwargs)

    bridge = make_bridge("tstt", transcriber=slow_transcriber)
    bridge.record(chunks=200)

    assert bridge.controller.stop_session()["last_transcript"]["transcript"] == (
        "the whole text"
    )


# A long recording needs more time to be sent again than the usual stop wait,
# so the stop waits for it instead of abandoning the session.
def test_stop_waits_for_a_long_recording_to_be_sent_again(make_bridge, monkeypatch):
    monkeypatch.setattr(bridge_module, "SESSION_STOP_WAIT_S", 0.1)
    replayed = threading.Event()

    def slow_replay() -> str:
        replayed.wait(timeout=1.5)
        return "the whole text"

    bridge = make_bridge("willow", _Willow("partial", slow_replay, lost_after=1))
    # 20 s of audio allow 7.5 s more.
    bridge.record(chunks=200)

    assert bridge.controller.stop_session()["last_transcript"]["transcript"] == (
        "the whole text"
    )
