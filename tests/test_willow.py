from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import socket
import ssl
import subprocess
import threading
import time
import wave
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlparse

import pytest
from websockets.sync.server import serve

import local_ai_dictation.cli as cli_module
import local_ai_dictation.willow as willow_module
from local_ai_dictation.cli import main
from local_ai_dictation.errors import ModelError
from local_ai_dictation.types import DictationConfig
from local_ai_dictation.willow import (
    WillowEngine,
    WillowProtocol,
    WillowSession,
    WillowStreamingSession,
    _model_error_for_socket_failure,
    load_session,
    resolve_session_path,
    session_path,
    transcribe_wav,
)


def _write_wav(path: Path, pcm: bytes) -> None:
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16_000)
        handle.writeframes(pcm)


def test_load_session_reads_willow_linux_supabase_storage(tmp_path: Path):
    session = {
        "access_token": "secret-access-token",
        "user": {"id": "user-123", "email": "person@example.com"},
    }
    path = tmp_path / "supabase-session.json"
    path.write_text(
        json.dumps({"sb-db-auth-token": json.dumps(session)}), encoding="utf-8"
    )

    loaded = load_session(path=path, env={})

    assert loaded.access_token == "secret-access-token"
    assert loaded.user_id == "user-123"


def test_owned_session_path_is_preferred_over_legacy_path(tmp_path: Path):
    env = {"XDG_STATE_HOME": str(tmp_path / "state")}
    owned = session_path(env)
    legacy = tmp_path / "state" / "willow-linux" / "supabase-session.json"
    owned.parent.mkdir(parents=True)
    legacy.parent.mkdir(parents=True)
    owned.write_text(json.dumps({"token": "owned"}), encoding="utf-8")
    legacy.write_text(json.dumps({"token": "legacy"}), encoding="utf-8")

    assert resolve_session_path(env) == owned


def test_legacy_session_is_migrated_to_minimal_owned_file(tmp_path: Path):
    env = {"XDG_STATE_HOME": str(tmp_path / "state")}
    legacy = tmp_path / "state" / "willow-linux" / "supabase-session.json"
    legacy.parent.mkdir(parents=True)
    legacy.write_text(
        json.dumps(
            {
                "sb-db-auth-token": json.dumps(
                    {
                        "access_token": "legacy-access",
                        "refresh_token": "legacy-refresh",
                        "provider_token": "must-not-be-copied",
                        "expires_at": 4_000_000_000,
                        "user": {"id": "legacy-user", "email": "private@example.com"},
                    }
                )
            }
        ),
        encoding="utf-8",
    )

    loaded = load_session(env=env)
    owned = session_path(env)
    stored = json.loads(owned.read_text(encoding="utf-8"))

    assert loaded.access_token == "legacy-access"
    assert resolve_session_path(env) == owned
    assert stored == {
        "access_token": "legacy-access",
        "refresh_token": "legacy-refresh",
        "expires_at": 4_000_000_000.0,
        "user_id": "legacy-user",
    }
    assert owned.stat().st_mode & 0o777 == 0o600


def test_willow_session_import_cli_writes_private_minimal_file(
    tmp_path: Path, monkeypatch, capsys
):
    state_home = tmp_path / "state"
    source = tmp_path / "official-session.json"
    source.write_text(
        json.dumps(
            {
                "access_token": "official-access",
                "refresh_token": "official-refresh",
                "provider_token": "remove-me",
                "expires_at": 4_000_000_000,
                "user": {"id": "official-user", "email": "private@example.com"},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("XDG_STATE_HOME", str(state_home))

    assert main(["willow-session", "import", str(source), "--json"]) == 0

    payload = json.loads(capsys.readouterr().out)
    owned = state_home / "local-ai-dictation" / "willow-session.json"
    stored = json.loads(owned.read_text(encoding="utf-8"))
    assert payload["ready"] is True
    assert payload["session_path"] == str(owned)
    assert "access_token" not in payload
    assert "refresh_token" not in payload
    assert "provider_token" not in stored
    assert stored["user_id"] == "official-user"
    assert owned.stat().st_mode & 0o777 == 0o600


def test_willow_session_login_cli_completes_google_pkce_and_writes_private_session(
    tmp_path: Path, monkeypatch, capsys
):
    state_home = tmp_path / "state"
    opened_urls: list[str] = []
    requests = []
    restarted: list[tuple[str, int]] = []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def read(self):
            return json.dumps(
                {
                    "access_token": "oauth-access",
                    "refresh_token": "oauth-refresh",
                    "expires_at": 4_000_000_000,
                    "provider_token": "must-not-be-stored",
                    "user": {"id": "oauth-user", "email": "private@example.com"},
                }
            ).encode("utf-8")

    def fake_urlopen(request, timeout):
        requests.append((request, timeout))
        return Response()

    monkeypatch.setenv("XDG_STATE_HOME", str(state_home))
    monkeypatch.setattr(
        willow_module.webbrowser, "open", lambda url: opened_urls.append(url) or True
    )
    monkeypatch.setattr(willow_module, "urlopen", fake_urlopen)
    # Plain input() so the pasted callback URL echoes in plaintext.
    monkeypatch.setattr(
        "builtins.input",
        lambda _prompt: "https://willowvoice.com/success-open-app?code=oauth-code",
    )
    monkeypatch.setattr(cli_module, "_find_bridge_pids", lambda host, port: [123])
    monkeypatch.setattr(
        cli_module,
        "_restart_local_bridge",
        lambda host, port: restarted.append((host, port)),
    )

    assert main(["willow-session", "login", "--json"]) == 0

    assert len(opened_urls) == 1
    authorize_url = opened_urls[0]
    assert authorize_url.startswith("https://db.willowvoice.com/auth/v1/authorize?")
    assert "provider=google" in authorize_url
    assert (
        "redirect_to=https%3A%2F%2Fwillowvoice.com%2Fsuccess-open-app" in authorize_url
    )
    authorize_query = parse_qs(urlparse(authorize_url).query)
    assert authorize_query["code_challenge_method"] == ["s256"]
    assert len(requests) == 1
    request, timeout = requests[0]
    request_body = json.loads(request.data.decode("utf-8"))
    expected_challenge = (
        base64.urlsafe_b64encode(
            hashlib.sha256(request_body["code_verifier"].encode("ascii")).digest()
        )
        .rstrip(b"=")
        .decode("ascii")
    )
    assert authorize_query["code_challenge"] == [expected_challenge]
    assert (
        request.full_url == "https://db.willowvoice.com/auth/v1/token?grant_type=pkce"
    )
    assert request_body["auth_code"] == "oauth-code"
    assert request_body["code_verifier"]
    assert timeout == 8.0

    payload = json.loads(capsys.readouterr().out)
    owned = state_home / "local-ai-dictation" / "willow-session.json"
    stored = json.loads(owned.read_text(encoding="utf-8"))
    assert payload["ready"] is True
    assert stored == {
        "access_token": "oauth-access",
        "refresh_token": "oauth-refresh",
        "expires_at": 4_000_000_000.0,
        "user_id": "oauth-user",
    }
    assert owned.stat().st_mode & 0o777 == 0o600
    assert restarted == [("127.0.0.1", 8765)]


def test_google_oauth_exchange_converts_expires_in_to_absolute_expiry(monkeypatch):
    class Response:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def read(self):
            return json.dumps(
                {
                    "access_token": "oauth-access",
                    "refresh_token": "oauth-refresh",
                    "expires_in": 3600,
                    "user": {"id": "oauth-user"},
                }
            ).encode("utf-8")

    monkeypatch.setattr(willow_module, "urlopen", lambda request, timeout: Response())
    monkeypatch.setattr(willow_module.time, "time", lambda: 1_000.0)

    session = willow_module._exchange_oauth_code("oauth-code", "pkce-verifier")

    assert session.expires_at == 4_600.0


def test_willow_session_login_rejects_callback_from_another_host(
    tmp_path: Path, monkeypatch
):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setattr(willow_module.webbrowser, "open", lambda url: True)
    monkeypatch.setattr(
        "builtins.input",
        lambda _prompt: "https://attacker.example/success-open-app?code=stolen-code",
    )
    monkeypatch.setattr(
        willow_module,
        "urlopen",
        lambda request, timeout: pytest.fail("invalid callback must not be exchanged"),
    )

    with pytest.raises(Exception, match="success URL from willowvoice.com"):
        main(["willow-session", "login"])

    assert not (
        tmp_path / "state" / "local-ai-dictation" / "willow-session.json"
    ).exists()


def test_load_session_accepts_explicit_environment_token():
    loaded = load_session(
        env={"WILLOW_ACCESS_TOKEN": "environment-token", "WILLOW_USER_ID": "env-user"}
    )

    assert loaded.access_token == "environment-token"
    assert loaded.user_id == "env-user"


def test_refresh_response_converts_expires_in_to_absolute_expiry(monkeypatch):
    class Response:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def read(self):
            return json.dumps(
                {
                    "access_token": "fresh-token",
                    "refresh_token": "fresh-refresh-token",
                    "expires_in": 3600,
                    "user": {"id": "user-123"},
                }
            ).encode("utf-8")

    monkeypatch.setattr(willow_module, "urlopen", lambda request, timeout: Response())
    monkeypatch.setattr(willow_module.time, "time", lambda: 1_000.0)

    refreshed = willow_module._refresh_session(
        WillowSession("old-token", "user-123", "old-refresh", 1.0)
    )

    assert refreshed.expires_at == 4_600.0


def test_rejected_refresh_token_is_reported_as_auth_required(monkeypatch):
    def refused(request, timeout):
        raise HTTPError(
            request.full_url,
            400,
            "Bad Request",
            None,
            io.BytesIO(b'{"error":"Invalid Refresh Token: refresh token has expired"}'),
        )

    monkeypatch.setattr(willow_module, "urlopen", refused)

    with pytest.raises(ModelError) as excinfo:
        willow_module._refresh_session(
            WillowSession("old-token", "user-123", "old-refresh", 1.0)
        )

    assert excinfo.value.code == "WILLOW_AUTH_REQUIRED"
    assert "willow-session login" in excinfo.value.message
    assert "Invalid Refresh Token" in excinfo.value.message


def test_refresh_server_error_stays_a_transparent_refresh_failure(monkeypatch):
    def unavailable(request, timeout):
        raise HTTPError(
            request.full_url, 503, "Service Unavailable", None, io.BytesIO(b"")
        )

    monkeypatch.setattr(willow_module, "urlopen", unavailable)

    with pytest.raises(ModelError) as excinfo:
        willow_module._refresh_session(
            WillowSession("old-token", "user-123", "old-refresh", 1.0)
        )

    assert excinfo.value.code == "MODEL_IMPORT_FAILED"
    assert "Could not refresh Willow login" in excinfo.value.message


def test_missing_session_file_is_reported_as_auth_required(tmp_path: Path):
    with pytest.raises(ModelError) as excinfo:
        load_session(env={"HOME": str(tmp_path)})

    assert excinfo.value.code == "WILLOW_AUTH_REQUIRED"
    assert "willow-session login" in excinfo.value.message


def test_expired_session_is_refreshed_and_persisted(tmp_path: Path, monkeypatch):
    stored = {
        "access_token": "expired-token",
        "refresh_token": "old-refresh-token",
        "expires_at": 1,
        "user": {"id": "user-123"},
    }
    path = tmp_path / "supabase-session.json"
    path.write_text(
        json.dumps({"sb-db-auth-token": json.dumps(stored)}), encoding="utf-8"
    )
    monkeypatch.setattr(
        willow_module,
        "_refresh_session",
        lambda session: WillowSession(
            access_token="fresh-token",
            user_id="user-123",
            refresh_token="fresh-refresh-token",
            expires_at=4_000_000_000,
        ),
    )
    engine = WillowEngine(
        access_token="expired-token",
        user_id="user-123",
        refresh_token="old-refresh-token",
        expires_at=1,
        session_file=path,
    )

    engine._ensure_fresh_session()

    persisted = json.loads(
        next(iter(json.loads(path.read_text(encoding="utf-8")).values()))
    )
    assert persisted["access_token"] == "fresh-token"
    assert persisted["refresh_token"] == "fresh-refresh-token"
    assert persisted["expires_at"] == 4_000_000_000
    assert path.stat().st_mode & 0o777 == 0o600


def test_willow_protocol_reassembles_chunked_result():
    protocol = WillowProtocol(maximum_message_bytes=256)
    wires = protocol.encode(
        "dictation_result",
        {
            "actions": [{"type": "paste", "text": "Mock transcript"}],
            "padding": "x" * 500,
        },
    )

    received = None
    for wire in reversed(wires):
        envelope = protocol.accept(wire)
        if envelope is not None:
            received = envelope

    assert received is not None
    assert received["d"]["key"] == "dictation_result"
    assert received["d"]["data"]["actions"][0]["text"] == "Mock transcript"


def test_streaming_session_waits_for_health_handshake():
    health_received = threading.Event()
    allow_health = threading.Event()

    def handler(socket):
        incoming = WillowProtocol()
        outgoing = WillowProtocol()
        while True:
            envelope = incoming.accept(socket.recv())
            if envelope is None or envelope["d"]["key"] != "health_packet":
                continue
            health_received.set()
            assert allow_health.wait(timeout=2)
            socket.send(outgoing.encode("health_packet", {"ok": True})[0])
            try:
                while socket.recv():
                    pass
            except Exception:
                return

    with serve(handler, "127.0.0.1", 0) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        port = server.socket.getsockname()[1]
        engine = WillowEngine(
            access_token="test-token", endpoint=f"ws://127.0.0.1:{port}/transcribe"
        )
        session = engine.start_streaming()
        ready = threading.Event()
        waiter = threading.Thread(
            target=lambda: (session.wait_ready(), ready.set()), daemon=True
        )
        waiter.start()

        assert health_received.wait(timeout=2)
        assert ready.is_set() is False
        allow_health.set()
        assert ready.wait(timeout=2)

        session.cancel()
        waiter.join(timeout=1)
        server.shutdown()
        thread.join(timeout=2)


def test_streaming_session_cancel_unblocks_readiness_during_connect(monkeypatch):
    open_started = threading.Event()
    release_open = threading.Event()
    engine = WillowEngine(
        access_token="test-token", connect_timeout=5.0, result_timeout=1.0
    )

    def blocked_open():
        open_started.set()
        assert release_open.wait(timeout=2)
        raise RuntimeError("cancelled connection")

    monkeypatch.setattr(engine, "_open_socket", blocked_open)
    session = engine.start_streaming()
    assert open_started.wait(timeout=1)
    ready_errors: list[Exception] = []

    def wait_ready():
        try:
            session.wait_ready()
        except Exception as exc:
            ready_errors.append(exc)

    waiter = threading.Thread(target=wait_ready, daemon=True)
    waiter.start()
    cancel_started = time.perf_counter()
    session.cancel()
    cancel_elapsed = time.perf_counter() - cancel_started
    waiter.join(timeout=0.5)
    release_open.set()

    assert cancel_elapsed < 0.2
    assert waiter.is_alive() is False
    assert ready_errors
    session._thread.join(timeout=0.5)
    assert session._thread.is_alive() is False


def test_streaming_session_finish_unblocks_when_full_queue_is_cancelled(monkeypatch):
    open_started = threading.Event()
    release_open = threading.Event()
    engine = WillowEngine(
        access_token="test-token", connect_timeout=1.0, result_timeout=1.0
    )

    def blocked_open():
        open_started.set()
        assert release_open.wait(timeout=3)
        raise RuntimeError("cancelled connection")

    monkeypatch.setattr(engine, "_open_socket", blocked_open)
    session = engine.start_streaming()
    assert open_started.wait(timeout=1)
    for _ in range(willow_module.AUDIO_QUEUE_MAX_CHUNKS):
        session.send_audio(b"\x00\x00")

    finish_errors: list[Exception] = []

    def finish():
        try:
            session.finish()
        except Exception as exc:
            finish_errors.append(exc)

    finisher = threading.Thread(target=finish, daemon=True)
    finisher.start()
    time.sleep(0.15)
    session.cancel()

    finisher.join(timeout=1)
    release_open.set()

    assert finisher.is_alive() is False
    assert finish_errors


@pytest.fixture(params=["ws", "wss"])
def stalled_willow(request, tmp_path, monkeypatch):
    """The endpoint of a server that stops reading after the handshake."""
    tls = None
    if request.param == "wss":
        certificate, key = tmp_path / "cert.pem", tmp_path / "key.pem"
        subprocess.run(
            ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes"]
            + ["-keyout", str(key), "-out", str(certificate), "-days", "2"]
            + ["-subj", "/CN=127.0.0.1", "-addext", "subjectAltName=IP:127.0.0.1"],
            check=True,
            capture_output=True,
        )
        tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        tls.load_cert_chain(certificate, key)
        monkeypatch.setenv("SSL_CERT_FILE", str(certificate))
    test_over = threading.Event()

    def handler(connection):
        connection.recv()
        connection.send(WillowProtocol().encode("health_packet", {})[0])
        # The library reads a few messages ahead, then nothing more.
        test_over.wait(timeout=60)

    with serve(handler, "127.0.0.1", 0, ssl=tls) as server:
        server.socket.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8192)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        port = server.socket.getsockname()[1]
        yield f"{request.param}://127.0.0.1:{port}/transcribe"
        test_over.set()


# A connection that stops moving data without closing blocks the send. The
# library's close() waits for that send, so cancel() once hung for minutes, and
# with it the stop, its watchdog and the next key press.
def test_cancel_ends_a_session_that_is_blocked_in_a_send(stalled_willow, monkeypatch):
    monkeypatch.setattr(willow_module, "AUDIO_QUEUE_PUT_TIMEOUT", 0.3)
    # Fill the connection at once; this test is not about the pace.
    monkeypatch.setattr(willow_module, "MAX_SEND_SPEED", 10_000, raising=False)
    session = WillowEngine(
        access_token="test-token", endpoint=stalled_willow
    ).start_streaming()
    session.wait_ready()
    noise = os.urandom(32_000)  # The connection compresses anything simpler.
    with pytest.raises(ModelError, match="Timed out queueing Willow audio"):
        for _ in range(2000):
            session.send_audio(noise)

    # The worker, the watchdog and the stop can all cancel at once.
    cancels = [threading.Thread(target=session.cancel, daemon=True) for _ in range(3)]
    started = time.monotonic()
    for thread in cancels:
        thread.start()
    for thread in cancels:
        thread.join(timeout=max(0, started + 5 - time.monotonic()))

    assert not any(thread.is_alive() for thread in cancels)
    with pytest.raises(ModelError, match="cancelled"):
        session.finish()


# The time to send a long recording again grows with its length, so a connection
# that stalls meanwhile must end the attempt on its own.
def test_finish_gives_up_when_the_connection_stalls(stalled_willow, monkeypatch):
    monkeypatch.setattr(willow_module, "SEND_STALL_S", 0.5, raising=False)
    session = WillowEngine(
        access_token="test-token", endpoint=stalled_willow
    ).start_streaming()
    session.wait_ready()
    session.send_audio(os.urandom(32_000 * 120))  # 15 s at full speed.

    started = time.monotonic()
    with pytest.raises(ModelError, match="Timed out"):
        session.finish()

    assert time.monotonic() - started < 8


def test_finish_rejects_cancelled_empty_transcript():
    engine = WillowEngine(access_token="test-token")
    session = WillowStreamingSession.__new__(WillowStreamingSession)
    session._engine = engine
    session._cancelled = threading.Event()
    session._cancelled.set()
    session._finished = threading.Event()
    session._finished.set()
    session._finish_requested = True
    session._ready = threading.Event()
    session._state_lock = threading.Lock()
    session._transcript = ""
    session._error = None

    with pytest.raises(ModelError, match="cancelled"):
        session.finish()


def test_socket_auth_rejection_is_not_a_transport_failure():
    error = _model_error_for_socket_failure(
        RuntimeError("server rejected WebSocket connection: HTTP 401")
    )

    assert error.code == "WILLOW_AUTH_REQUIRED"
    assert "willow-session login" in error.message


def _finish_against(on_audio, on_flush, pcm=b"\x01\x00" * 512, result_timeout=5.0):
    """Send pcm to a local Willow server, wait for on_audio, and finish."""
    audio_handled = threading.Event()

    def handler(socket):
        incoming = WillowProtocol()
        outgoing = WillowProtocol()

        def reply(key, data):
            socket.send(outgoing.encode(key, data)[0])

        while True:
            envelope = incoming.accept(socket.recv())
            if envelope is None:
                continue
            key = envelope["d"]["key"]
            if key == "health_packet":
                reply("health_packet", {"ok": True})
            elif key == "audio_packet" and not audio_handled.is_set():
                on_audio(reply)
                audio_handled.set()
            elif key == "flush_packet":
                on_flush(reply)
                socket.close(code=1000, reason="Session complete")
                return

    with serve(handler, "127.0.0.1", 0) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        port = server.socket.getsockname()[1]
        engine = WillowEngine(
            access_token="test-token",
            endpoint=f"ws://127.0.0.1:{port}/transcribe",
            result_timeout=result_timeout,
        )
        session = engine.start_streaming()
        try:
            session.send_audio(pcm)
            assert audio_handled.wait(timeout=2)
            time.sleep(0.05)
            return session.finish()
        finally:
            server.shutdown()
            thread.join(timeout=2)


def _nothing(_reply) -> None:
    return


def _text(text):
    return lambda reply: reply(
        "result_actions", [{"type": "paste", "text": text}] if text else []
    )


# A blank result is a failure that the bridge can retry, and the log must tell
# an explicit empty answer from a close without one. Willow answers noise with
# result_actions [] and then closes with 1000 "Session complete".
@pytest.mark.parametrize(
    ("on_flush", "outcome", "message"),
    [
        pytest.param(_text(""), "empty_result", "empty result", id="empty"),
        pytest.param(_text(" "), "empty_result", "empty result", id="blank"),
        pytest.param(
            _nothing, "closed_without_result", "without a result", id="closed"
        ),
    ],
)
def test_finish_reports_why_no_text_came_back(on_flush, outcome, message):
    with pytest.raises(ModelError, match="returned no text") as error:
        _finish_against(_nothing, on_flush)

    assert error.value.outcome == outcome
    assert message in error.value.message


# A result that arrives before the flush covers only part of the recording.
def test_finish_does_not_return_a_result_from_before_the_flush():
    assert _finish_against(_text("Partial"), _text("The whole text")) == (
        "The whole text"
    )


# A fixed wait for the result would make some length of recording fail always,
# so the wait grows with the audio.
def test_finish_waits_longer_for_the_result_of_a_longer_recording():
    def slow_result(reply):
        time.sleep(0.8)
        _text("Replayed")(reply)

    twenty_seconds = b"\x01\x00" * 16_000 * 20
    assert (
        _finish_against(_nothing, slow_result, twenty_seconds, result_timeout=0.3)
        == "Replayed"
    )


def test_streaming_session_sends_audio_before_flush():
    pcm = bytes(range(256)) * 8
    audio_received = threading.Event()
    flush_received = threading.Event()
    received_audio: list[bytes] = []

    def handler(socket):
        incoming = WillowProtocol()
        outgoing = WillowProtocol()
        while True:
            envelope = incoming.accept(socket.recv())
            if envelope is None:
                continue
            key = envelope["d"]["key"]
            if key == "health_packet":
                socket.send(outgoing.encode("health_packet", {"ok": True})[0])
            elif key == "audio_packet":
                received_audio.append(envelope["d"]["data"])
                audio_received.set()
            elif key == "flush_packet":
                flush_received.set()
                socket.send(
                    outgoing.encode(
                        "dictation_result",
                        {"actions": [{"type": "paste", "text": "Realtime transcript"}]},
                    )[0]
                )
                return

    with serve(handler, "127.0.0.1", 0) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        port = server.socket.getsockname()[1]
        engine = WillowEngine(
            access_token="test-token", endpoint=f"ws://127.0.0.1:{port}/transcribe"
        )

        session = engine.start_streaming()
        session.wait_ready()
        session.send_audio(pcm[:1024])

        assert audio_received.wait(timeout=2)
        assert flush_received.is_set() is False

        session.send_audio(pcm[1024:])
        result = session.finish()
        server.shutdown()
        thread.join(timeout=2)

    assert result == "Realtime transcript"
    assert b"".join(received_audio) == pcm


def test_streaming_session_buffers_audio_sent_before_handshake_ready(repo_fixture_dir):
    # The bridge starts capture before wait_ready() returns; PCM captured during
    # the Willow handshake must be buffered and still delivered to the server,
    # so the first seconds of speech are not lost. Uses the repo's prerecorded
    # fixture (1s of 16kHz mono speech) so the whole utterance is captured while
    # the simulated handshake is still pending.
    import wave

    with wave.open(str(repo_fixture_dir / "short_16k.wav"), "rb") as handle:
        pcm = handle.readframes(handle.getnframes())
    health_received = threading.Event()
    allow_health = threading.Event()
    received_audio: list[bytes] = []
    flush_received = threading.Event()

    def handler(socket):
        incoming = WillowProtocol()
        outgoing = WillowProtocol()
        while True:
            envelope = incoming.accept(socket.recv())
            if envelope is None or envelope["d"]["key"] != "health_packet":
                continue
            health_received.set()
            assert allow_health.wait(timeout=2)
            socket.send(outgoing.encode("health_packet", {"ok": True})[0])
            break
        while True:
            envelope = incoming.accept(socket.recv())
            if envelope is None:
                continue
            key = envelope["d"]["key"]
            if key == "audio_packet":
                received_audio.append(envelope["d"]["data"])
            elif key == "flush_packet":
                flush_received.set()
                socket.send(
                    outgoing.encode(
                        "dictation_result",
                        {
                            "actions": [
                                {"type": "paste", "text": "Buffered start transcript"}
                            ]
                        },
                    )[0]
                )
                return

    with serve(handler, "127.0.0.1", 0) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        port = server.socket.getsockname()[1]
        engine = WillowEngine(
            access_token="test-token", endpoint=f"ws://127.0.0.1:{port}/transcribe"
        )

        session = engine.start_streaming()
        assert health_received.wait(timeout=2)
        # The handshake has not completed yet, but capture is already feeding PCM.
        session.send_audio(pcm)
        assert allow_health.is_set() is False

        allow_health.set()
        result = session.finish()
        server.shutdown()
        thread.join(timeout=2)

    assert result == "Buffered start transcript"
    assert flush_received.is_set()
    assert b"".join(received_audio) == pcm


def test_streaming_session_send_audio_is_silent_after_self_terminated_session(
    monkeypatch,
):
    # If the Willow handshake fails while capture is still feeding the session,
    # send_audio must drop audio quietly instead of raising out of the recorder.
    release_open = threading.Event()
    engine = WillowEngine(
        access_token="test-token", connect_timeout=1.0, result_timeout=1.0
    )

    def failing_open():
        release_open.wait(timeout=2)
        raise RuntimeError("handshake failed")

    monkeypatch.setattr(engine, "_open_socket", failing_open)
    session = engine.start_streaming()
    # send_audio while the handshake is still in flight buffers normally.
    session.send_audio(b"\x00\x00" * 100)
    release_open.set()
    # Once the session ends on its own, further audio must not raise.
    deadline = time.monotonic() + 2.0
    while not session._finished.is_set() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert session._finished.is_set()
    # A handshake failure must not stop capture: the bridge replays the
    # captured audio into a fresh session instead.
    assert session.ended_while_streaming() is False
    session.send_audio(b"\x00\x00" * 100)

    finish_errors: list[Exception] = []
    try:
        session.finish()
    except Exception as exc:
        finish_errors.append(exc)
    assert finish_errors  # the underlying handshake error still surfaces


def test_streaming_session_reports_server_close_during_capture():
    # Willow can close a ready session on its own ("Session complete"). The
    # bridge must learn this, so that it sends the whole recording to a new
    # session instead of taking text for the part that Willow heard.
    def handler(socket):
        incoming = WillowProtocol()
        outgoing = WillowProtocol()
        while True:
            envelope = incoming.accept(socket.recv())
            if envelope is None:
                continue
            key = envelope["d"]["key"]
            if key == "health_packet":
                socket.send(outgoing.encode("health_packet", {"ok": True})[0])
            elif key == "audio_packet":
                socket.close(code=1000, reason="Session complete")
                return

    with serve(handler, "127.0.0.1", 0) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        port = server.socket.getsockname()[1]
        engine = WillowEngine(
            access_token="test-token", endpoint=f"ws://127.0.0.1:{port}/transcribe"
        )
        session = engine.start_streaming()
        session.wait_ready()
        assert session.ended_while_streaming() is False

        deadline = time.monotonic() + 2.0
        while not session.ended_while_streaming() and time.monotonic() < deadline:
            session.send_audio(b"\x01\x00" * 512)
            time.sleep(0.01)

        assert session.ended_while_streaming() is True
        with pytest.raises(ModelError, match="Session complete"):
            session.finish()
        server.shutdown()
        thread.join(timeout=2)


def test_streaming_session_finish_and_cancel_are_not_server_ends():
    def handler(socket):
        incoming = WillowProtocol()
        outgoing = WillowProtocol()
        while True:
            envelope = incoming.accept(socket.recv())
            if envelope is None:
                continue
            key = envelope["d"]["key"]
            if key == "health_packet":
                socket.send(outgoing.encode("health_packet", {"ok": True})[0])
            elif key == "flush_packet":
                socket.send(
                    outgoing.encode(
                        "dictation_result",
                        {"actions": [{"type": "paste", "text": "Done"}]},
                    )[0]
                )
                return

    with serve(handler, "127.0.0.1", 0) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        port = server.socket.getsockname()[1]
        engine = WillowEngine(
            access_token="test-token", endpoint=f"ws://127.0.0.1:{port}/transcribe"
        )
        finished = engine.start_streaming()
        finished.wait_ready()
        finished.send_audio(b"\x01\x00" * 512)
        assert finished.finish() == "Done"
        assert finished.ended_while_streaming() is False

        cancelled = engine.start_streaming()
        cancelled.wait_ready()
        cancelled.cancel()
        assert cancelled.ended_while_streaming() is False
        server.shutdown()
        thread.join(timeout=2)


def test_streaming_session_cancel_racing_the_end_check_is_not_a_server_end(
    monkeypatch,
):
    # cancel() may run while the bridge's capture thread asks whether the
    # session ended. A cancellation must never be reported as a server end.
    class _IdleSocket:
        def __enter__(self):
            return self

        def __exit__(self, *_exc_info):
            return False

        def close(self) -> None:
            return

    engine = WillowEngine(access_token="test-token")
    monkeypatch.setattr(engine, "_ensure_fresh_session", lambda: None)
    monkeypatch.setattr(engine, "_open_socket", lambda: _IdleSocket())
    monkeypatch.setattr(engine, "_initialize_realtime_socket", lambda *args: None)
    session = engine.start_streaming()
    session.wait_ready()

    ready = session._ready

    class _CancelOnReadyCheck:
        # Runs a full cancel() in the middle of the end check.
        def is_set(self) -> bool:
            canceller = threading.Thread(target=session.cancel, daemon=True)
            canceller.start()
            canceller.join(timeout=0.5)
            return ready.is_set()

        def __getattr__(self, name):
            return getattr(ready, name)

    session._ready = _CancelOnReadyCheck()

    assert session.ended_while_streaming() is False
    session._ready = ready
    session._thread.join(timeout=2)
    assert session._finished.is_set()
    assert session.ended_while_streaming() is False


def test_transcribe_wav_sends_willow_handshake_and_recording(tmp_path: Path):
    pcm = bytes(range(256)) * 10
    fixture = tmp_path / "spoken.wav"
    _write_wav(fixture, pcm)
    received: list[dict] = []
    request: dict[str, str] = {}

    def handler(socket):
        request["path"] = socket.request.path
        request["authorization"] = socket.request.headers.get("Authorization", "")
        incoming = WillowProtocol()
        outgoing = WillowProtocol(maximum_message_bytes=256)
        while True:
            envelope = incoming.accept(socket.recv())
            if envelope is None:
                continue
            received.append(envelope)
            key = envelope["d"]["key"]
            if key == "health_packet":
                socket.send(outgoing.encode("health_packet", {"ok": True})[0])
            if key == "flush_packet":
                for wire in reversed(
                    outgoing.encode(
                        "dictation_result",
                        {
                            "actions": [
                                {"type": "paste", "text": "Recorded speech transcript"}
                            ],
                            "padding": "x" * 500,
                        },
                    )
                ):
                    socket.send(wire)
                return

    with serve(handler, "127.0.0.1", 0) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        port = server.socket.getsockname()[1]
        engine = WillowEngine(
            access_token="test-token",
            user_id="user-123",
            endpoint=f"ws://127.0.0.1:{port}/transcribe",
        )
        result = transcribe_wav(engine, fixture)
        server.shutdown()
        thread.join(timeout=2)

    assert result.text == "Recorded speech transcript"
    assert result.device == "cloud"
    assert result.metadata["backend"] == "willow"
    assert request["authorization"] == "Bearer test-token"
    assert "client=linux" in request["path"]
    assert "protocol_version=3" in request["path"]
    assert "userID=user-123" in request["path"]
    keys = [envelope["d"]["key"] for envelope in received]
    assert keys == [
        "health_packet",
        "selected_languages",
        "glossary",
        "type",
        "llm_type",
        "user_preferences",
        "assistant_enabled",
        "force_assistant",
        "smart_insertion_enabled",
        "press_enter_enabled",
        "audio_packet",
        "audio_packet",
        "audio_packet",
        "flush_packet",
    ]
    audio = b"".join(
        envelope["d"]["data"]
        for envelope in received
        if envelope["d"]["key"] == "audio_packet"
    )
    assert audio == pcm


def test_check_model_cache_rejects_expired_unrefreshable_session(tmp_path: Path):
    path = tmp_path / "state" / "willow-linux" / "supabase-session.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "sb-db-auth-token": json.dumps(
                    {
                        "access_token": "expired-token",
                        "expires_at": 1,
                        "user": {"id": "user-123"},
                    }
                )
            }
        ),
        encoding="utf-8",
    )

    status = willow_module.check_model_cache(
        env={"XDG_STATE_HOME": str(tmp_path / "state")}
    )

    assert status["import_ready"] is False
    assert "refresh token" in status["import_error"]
    assert "willow-session login" in status["import_error"]


def test_willow_engine_requires_a_session(monkeypatch):
    monkeypatch.delenv("WILLOW_ACCESS_TOKEN", raising=False)
    monkeypatch.setenv("HOME", "/path/that/does/not/exist")
    config = DictationConfig(backend="willow")

    with pytest.raises(Exception, match="Willow session required"):
        WillowEngine.from_config(config, env={"HOME": "/path/that/does/not/exist"})


class _RotatingTokens:
    """Supabase's refresh rotation as Willow uses it: each refresh token works once,
    and reusing one revokes the login ("Invalid Refresh Token: Already Used")."""

    def __init__(self, first: str, delay: float = 0.0) -> None:
        self.valid = {first}
        self.used: list[str] = []
        self.revoked = False
        self.delay = delay
        self._lock = threading.Lock()
        self._count = 0

    def refresh(self, session: WillowSession) -> WillowSession:
        time.sleep(self.delay)
        with self._lock:
            self.used.append(session.refresh_token)
            if self.revoked or session.refresh_token not in self.valid:
                self.revoked = True
                raise ModelError(
                    "WILLOW_AUTH_REQUIRED", "Invalid Refresh Token: Already Used"
                )
            self.valid.discard(session.refresh_token)
            self._count += 1
            token = f"refresh-{self._count}"
            self.valid.add(token)
            return WillowSession(
                access_token=f"access-{self._count}",
                user_id="user-123",
                refresh_token=token,
                expires_at=4_000_000_000,
            )


def _shared_session(tmp_path: Path, **session) -> Path:
    path = tmp_path / "local-ai-dictation" / "willow-session.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(session), encoding="utf-8")
    return path


def _engine_from(path: Path) -> WillowEngine:
    stored = load_session(path=path, env={})
    return WillowEngine(
        access_token=stored.access_token,
        user_id=stored.user_id,
        refresh_token=stored.refresh_token,
        expires_at=stored.expires_at,
        session_file=path,
    )


def test_processes_sharing_a_session_refresh_it_once_and_keep_it_valid(
    tmp_path: Path, monkeypatch
):
    # Several processes (the bridge, a CLI run, another client) can load one session
    # file. Each holds the refresh token in memory; two refreshes with the same token
    # revoke the login for all of them.
    path = _shared_session(
        tmp_path,
        access_token="access-0",
        refresh_token="refresh-0",
        expires_at=1,
        user_id="user-123",
    )
    tokens = _RotatingTokens("refresh-0", delay=0.2)
    monkeypatch.setattr(willow_module, "_refresh_session", tokens.refresh)
    engines = [_engine_from(path) for _ in range(3)]
    errors: list[BaseException] = []

    def refresh(engine: WillowEngine) -> None:
        try:
            engine._ensure_fresh_session()
        except BaseException as exc:  # noqa: BLE001 - reported by the assertion
            errors.append(exc)

    threads = [threading.Thread(target=refresh, args=(e,)) for e in engines]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert tokens.used == ["refresh-0"]
    assert tokens.revoked is False
    assert {e._access_token for e in engines} == {"access-1"}
    assert {e._refresh_token for e in engines} == {"refresh-1"}
    assert json.loads(path.read_text(encoding="utf-8"))["refresh_token"] == "refresh-1"


def test_a_process_adopts_the_session_another_one_refreshed_meanwhile(
    tmp_path: Path, monkeypatch
):
    path = _shared_session(
        tmp_path,
        access_token="access-0",
        refresh_token="refresh-0",
        expires_at=1,
        user_id="user-123",
    )
    tokens = _RotatingTokens("refresh-0")
    monkeypatch.setattr(willow_module, "_refresh_session", tokens.refresh)
    early, late = _engine_from(path), _engine_from(path)
    early._ensure_fresh_session()

    # late still holds refresh-0, which Supabase already rotated.
    late._ensure_fresh_session()

    assert tokens.used == ["refresh-0"]
    assert (late._access_token, late._refresh_token) == ("access-1", "refresh-1")


def test_a_process_refreshes_with_the_saved_token_when_that_one_expired_too(
    tmp_path: Path, monkeypatch
):
    path = _shared_session(
        tmp_path,
        access_token="access-0",
        refresh_token="refresh-0",
        expires_at=1,
        user_id="user-123",
    )
    tokens = _RotatingTokens("refresh-0")
    monkeypatch.setattr(willow_module, "_refresh_session", tokens.refresh)
    stale = _engine_from(path)
    _engine_from(path)._ensure_fresh_session()
    # The session another process saved has expired as well by now.
    saved = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**saved, "expires_at": 1}), encoding="utf-8")

    stale._ensure_fresh_session()

    assert tokens.used == ["refresh-0", "refresh-1"]
    assert tokens.revoked is False
    assert json.loads(path.read_text(encoding="utf-8"))["refresh_token"] == "refresh-2"


def test_a_new_login_reaches_a_running_process_at_its_next_refresh(
    tmp_path: Path, monkeypatch
):
    path = _shared_session(
        tmp_path,
        access_token="access-0",
        refresh_token="refresh-0",
        expires_at=1,
        user_id="user-123",
    )
    tokens = _RotatingTokens("refresh-0")
    monkeypatch.setattr(willow_module, "_refresh_session", tokens.refresh)
    running = _engine_from(path)
    willow_module._write_owned_session(
        WillowSession(
            access_token="login-access",
            user_id="user-123",
            refresh_token="login-refresh",
            expires_at=4_000_000_000,
        ),
        path,
    )

    running._ensure_fresh_session()

    assert tokens.used == []
    assert (running._access_token, running._refresh_token) == (
        "login-access",
        "login-refresh",
    )
    assert (
        json.loads(path.read_text(encoding="utf-8"))["refresh_token"] == "login-refresh"
    )


def test_the_refresh_lock_file_is_private(tmp_path: Path, monkeypatch):
    path = _shared_session(
        tmp_path,
        access_token="access-0",
        refresh_token="refresh-0",
        expires_at=1,
        user_id="user-123",
    )
    monkeypatch.setattr(
        willow_module, "_refresh_session", _RotatingTokens("refresh-0").refresh
    )

    _engine_from(path)._ensure_fresh_session()

    lock = path.with_name(".willow-session.json.lock")
    assert lock.stat().st_mode & 0o777 == 0o600


def test_a_late_migration_keeps_the_session_another_process_refreshed(
    tmp_path: Path, monkeypatch
):
    # Two processes start on the legacy session before the owned file exists. The
    # first migrates and refreshes; the second, which read the legacy file earlier,
    # must not put the used refresh token back.
    state = tmp_path / "state"
    legacy = state / "willow-linux" / "supabase-session.json"
    legacy.parent.mkdir(parents=True)
    legacy.write_text(
        json.dumps(
            {
                "sb-db-auth-token": json.dumps(
                    {
                        "access_token": "access-0",
                        "refresh_token": "refresh-0",
                        "expires_at": 1,
                        "user": {"id": "user-123"},
                    }
                )
            }
        ),
        encoding="utf-8",
    )
    env = {"XDG_STATE_HOME": str(state)}
    tokens = _RotatingTokens("refresh-0")
    monkeypatch.setattr(willow_module, "_refresh_session", tokens.refresh)
    real_find = willow_module._find_session
    late_read, go_on = threading.Event(), threading.Event()
    late_thread: list[threading.Thread] = []

    def find_then_wait(value):
        found = real_find(value)
        if threading.current_thread() in late_thread and not late_read.is_set():
            late_read.set()
            go_on.wait(5)
        return found

    monkeypatch.setattr(willow_module, "_find_session", find_then_wait)
    engines: dict[str, WillowEngine] = {}
    errors: list[BaseException] = []

    def start_late() -> None:
        try:
            engines["late"] = WillowEngine.from_config(
                DictationConfig(backend="willow"), env=env
            )
            engines["late"]._ensure_fresh_session()
        except BaseException as exc:  # noqa: BLE001 - reported by the assertion
            errors.append(exc)

    thread = threading.Thread(target=start_late)
    late_thread.append(thread)
    thread.start()
    assert late_read.wait(5)
    early = WillowEngine.from_config(DictationConfig(backend="willow"), env=env)
    early._ensure_fresh_session()
    go_on.set()
    thread.join(5)

    assert errors == []
    assert tokens.used == ["refresh-0"]
    assert engines["late"]._refresh_token == "refresh-1"
    owned = state / "local-ai-dictation" / "willow-session.json"
    assert json.loads(owned.read_text(encoding="utf-8"))["refresh_token"] == "refresh-1"


def test_a_login_saved_during_a_refresh_is_kept(tmp_path: Path, monkeypatch):
    path = _shared_session(
        tmp_path,
        access_token="access-0",
        refresh_token="refresh-0",
        expires_at=1,
        user_id="user-123",
    )
    monkeypatch.setattr(
        willow_module, "_refresh_session", _RotatingTokens("refresh-0").refresh
    )
    real_replace = willow_module._replace_stored_session
    persisting, go_on = threading.Event(), threading.Event()

    # Pause the refresh after it read the saved session and before it writes back.
    def replace_then_wait(value, old_access_token, refreshed):
        persisting.set()
        go_on.wait(5)
        return real_replace(value, old_access_token, refreshed)

    monkeypatch.setattr(willow_module, "_replace_stored_session", replace_then_wait)
    refresher = threading.Thread(target=_engine_from(path)._ensure_fresh_session)
    refresher.start()
    assert persisting.wait(5)
    login = threading.Thread(
        target=willow_module._write_owned_session,
        args=(
            WillowSession(
                access_token="login-access",
                user_id="user-123",
                refresh_token="login-refresh",
                expires_at=4_000_000_000,
            ),
            path,
        ),
    )
    login.start()
    login.join(0.3)
    go_on.set()
    refresher.join(5)
    login.join(5)

    assert (
        json.loads(path.read_text(encoding="utf-8"))["access_token"] == "login-access"
    )
