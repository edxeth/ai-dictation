"""Willow Voice cloud transcription adapter.

The wire protocol is derived from the unofficial willow-arch Linux client. Willow
selects Frontier Mini or Frontier Pro server-side according to the account plan.
"""

from __future__ import annotations

import base64
import fcntl
import hashlib
import json
import os
import queue
import re
import secrets
import socket as socket_module
import sys
import tempfile
import threading
import time
import wave
import webbrowser
from contextlib import closing, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlencode, urlparse
from urllib.request import Request, urlopen
from uuid import uuid4

import msgpack
from websockets.exceptions import ConnectionClosedOK
from websockets.sync.client import connect

from local_ai_dictation.errors import (
    MODEL_IMPORT_FAILED,
    MODEL_TRANSCRIBE_FAILED,
    WILLOW_AUTH_REQUIRED,
    ClosedWithoutResultError,
    ModelError,
    NoTextError,
)
from local_ai_dictation.types import DictationConfig, TranscriptionResult
from local_ai_dictation.willow_audio import PCM_PACKET_BYTES, SpeechTail, load_silero


def replay_seconds(pcm_bytes: int) -> float:
    """How long a session needs to send this much audio at full speed."""
    return pcm_bytes / PCM_BYTES_PER_SECOND / MAX_SEND_SPEED


def _model_error_for_socket_failure(exc: Exception) -> ModelError:
    text = str(exc)
    lowered = text.lower()
    if "http 401" in lowered or "http 403" in lowered:
        return ModelError(
            WILLOW_AUTH_REQUIRED,
            f"Willow session expired. Run `local-ai-dictation willow-session login` ({text})",
        )
    return ModelError(MODEL_TRANSCRIBE_FAILED, f"Willow transcription failed: {text}")


PRODUCTION_TRANSCRIBE_URL = "wss://middleware.willowvoice.com/transcribe"
SUPABASE_TOKEN_URL = "https://db.willowvoice.com/auth/v1/token?grant_type=refresh_token"
SUPABASE_PKCE_TOKEN_URL = "https://db.willowvoice.com/auth/v1/token?grant_type=pkce"
SUPABASE_AUTHORIZE_URL = "https://db.willowvoice.com/auth/v1/authorize"
SUPABASE_PUBLIC_KEY = "sb_publishable_zK_SHENTsKCbRZP0-1mkeA_HUlYW4wM"
WILLOW_OAUTH_REDIRECT_URL = "https://willowvoice.com/success-open-app"
DEFAULT_SESSION_PATH = (
    Path.home() / ".local" / "state" / "local-ai-dictation" / "willow-session.json"
)
PCM_BYTES_PER_SECOND = 32_000
# The most audio per second that a session sends, in seconds of audio. Measured
# on 2026-12-23: Willow gave the full text at 8 (361 s of audio, 4 of 4 runs).
# At 16, and for more than 30 s at once, it returned text for only the start of
# the audio as a normal result, or closed the session.
MAX_SEND_SPEED = 8
# The kernel sends what it holds at once when a stalled network recovers, so it
# may hold only a few seconds of audio.
SEND_BUFFER_BYTES = 128 * 1024
# A session ends when one packet cannot be sent for this long.
SEND_STALL_S = 10.0
AUDIO_QUEUE_MAX_CHUNKS = 512
AUDIO_QUEUE_PUT_TIMEOUT = 1.0
MAX_MESSAGE_BYTES = 8 * 1024 * 1024
_RESULT_KEYS = {"dictation_result", "result_actions"}
_TEXT_ACTION_TYPES = {"paste", "save"}
# An action type that may be logged; anything else could hold dictated text.
_LOGGABLE_ACTION_TYPE = re.compile(r"[A-Za-z][A-Za-z_-]{0,31}")
# How long cancel() waits for a polite close, and then for a forced one.
CANCEL_WAIT_S = 1.0


@dataclass(frozen=True)
class WillowSession:
    access_token: str
    user_id: str | None = None
    refresh_token: str | None = None
    expires_at: float | None = None


def _state_home(env: Mapping[str, str] | None = None) -> Path:
    source = os.environ if env is None else env
    state_home = source.get("XDG_STATE_HOME")
    if state_home:
        return Path(state_home)
    home = source.get("HOME")
    if home:
        return Path(home) / ".local" / "state"
    return DEFAULT_SESSION_PATH.parents[1]


def session_path(env: Mapping[str, str] | None = None) -> Path:
    return _state_home(env) / "local-ai-dictation" / "willow-session.json"


def legacy_session_path(env: Mapping[str, str] | None = None) -> Path:
    return _state_home(env) / "willow-linux" / "supabase-session.json"


def resolve_session_path(env: Mapping[str, str] | None = None) -> Path:
    owned_path = session_path(env)
    if owned_path.is_file() and not owned_path.is_symlink():
        return owned_path
    legacy_path = legacy_session_path(env)
    if legacy_path.is_file() and not legacy_path.is_symlink():
        return legacy_path
    return owned_path


def _find_session(value: Any) -> WillowSession | None:
    if isinstance(value, str):
        try:
            return _find_session(json.loads(value))
        except (json.JSONDecodeError, TypeError):
            return None
    if isinstance(value, list):
        for item in value:
            found = _find_session(item)
            if found is not None:
                return found
        return None
    if not isinstance(value, dict):
        return None

    access_token = value.get("access_token")
    if isinstance(access_token, str) and access_token:
        user = value.get("user")
        user_id = user.get("id") if isinstance(user, dict) else value.get("user_id")
        refresh_token = value.get("refresh_token")
        expires_at = value.get("expires_at")
        return WillowSession(
            access_token=access_token,
            user_id=user_id if isinstance(user_id, str) and user_id else None,
            refresh_token=refresh_token
            if isinstance(refresh_token, str) and refresh_token
            else None,
            expires_at=float(expires_at)
            if isinstance(expires_at, (int, float))
            else None,
        )
    for item in value.values():
        found = _find_session(item)
        if found is not None:
            return found
    return None


# Several processes can share one session file (the bridge, a CLI run, another
# client), each with the refresh token in memory. Willow rotates refresh tokens and
# revokes the whole login when one is used twice, so every write of a session file
# (login, import, migration, refresh) holds this lock across processes.
@contextmanager
def _session_lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor = os.open(_session_lock_path(path), os.O_RDWR | os.O_CREAT, 0o600)
    with os.fdopen(descriptor, "r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _session_lock_path(path: Path) -> Path:
    return path.with_name(f".{path.name}.lock")


def _write_owned_session(session: WillowSession, path: Path) -> None:
    _require_refresh_token(session)
    with _session_lock(path):
        _write_owned_session_locked(session, path)


def _require_refresh_token(session: WillowSession) -> None:
    if not session.refresh_token:
        raise ModelError(
            WILLOW_AUTH_REQUIRED,
            "Willow session does not contain a refresh token; run `local-ai-dictation willow-session login` to create a refreshable session",
        )


# The caller holds _session_lock(path).
def _write_owned_session_locked(session: WillowSession, path: Path) -> None:
    payload = {
        "access_token": session.access_token,
        "refresh_token": session.refresh_token,
        "expires_at": session.expires_at,
        "user_id": session.user_id,
    }
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(path.parent, 0o700)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        temporary_path = Path(handle.name)
        os.chmod(temporary_path, 0o600)
        json.dump(payload, handle, separators=(",", ":"))
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary_path, path)
    os.chmod(path, 0o600)


def import_session_file(
    source_path: Path,
    *,
    destination: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> Path:
    session = load_session(path=source_path, env=env)
    destination_path = session_path(env) if destination is None else destination
    _write_owned_session(session, destination_path)
    return destination_path


def _google_oauth_url(code_challenge: str) -> str:
    query = urlencode(
        {
            "provider": "google",
            "redirect_to": WILLOW_OAUTH_REDIRECT_URL,
            "code_challenge": code_challenge,
            "code_challenge_method": "s256",
        }
    )
    return f"{SUPABASE_AUTHORIZE_URL}?{query}"


def _oauth_callback_code(callback_url: str) -> str:
    parsed = urlparse(callback_url.strip())
    is_web_callback = (
        parsed.scheme == "https"
        and parsed.netloc == "willowvoice.com"
        and parsed.path == "/success-open-app"
    )
    is_app_callback = parsed.scheme == "willow" and parsed.netloc == "login-callback"
    if not (is_web_callback or is_app_callback):
        raise ModelError(
            MODEL_IMPORT_FAILED,
            "Willow login callback must be the success URL from willowvoice.com",
        )
    query = parse_qs(parsed.query)
    error = query.get("error_description", query.get("error", [""]))[0]
    if error:
        raise ModelError(MODEL_IMPORT_FAILED, f"Willow login failed: {error}")
    code = query.get("code", [""])[0].strip()
    if not code:
        raise ModelError(
            MODEL_IMPORT_FAILED,
            "Willow login callback does not contain an authorization code",
        )
    return code


def _session_from_token_payload(payload: Any, missing_message: str) -> WillowSession:
    session = _find_session(payload)
    if session is None:
        raise ModelError(MODEL_IMPORT_FAILED, missing_message)
    if (
        session.expires_at is None
        and isinstance(payload, dict)
        and isinstance(payload.get("expires_in"), (int, float))
    ):
        session = WillowSession(
            access_token=session.access_token,
            user_id=session.user_id,
            refresh_token=session.refresh_token,
            expires_at=time.time() + float(payload["expires_in"]),
        )
    return session


def _http_error_message(exc: HTTPError) -> str:
    try:
        payload = json.loads(exc.read(4096).decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return f"HTTP {exc.code}: {exc.reason}"
    if isinstance(payload, dict):
        for key in ("msg", "message", "error_description", "error"):
            detail = payload.get(key)
            if isinstance(detail, str) and detail.strip():
                return f"HTTP {exc.code}: {detail.strip()}"
    return f"HTTP {exc.code}: {exc.reason}"


def _exchange_oauth_code(code: str, code_verifier: str) -> WillowSession:
    request = Request(
        SUPABASE_PKCE_TOKEN_URL,
        data=json.dumps({"auth_code": code, "code_verifier": code_verifier}).encode(
            "utf-8"
        ),
        method="POST",
        headers={
            "apikey": SUPABASE_PUBLIC_KEY,
            "Authorization": f"Bearer {SUPABASE_PUBLIC_KEY}",
            "Content-Type": "application/json",
        },
    )
    try:
        with urlopen(request, timeout=8.0) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        raise ModelError(
            MODEL_IMPORT_FAILED,
            f"Could not complete Willow Google login: {_http_error_message(exc)}",
        ) from exc
    except Exception as exc:
        raise ModelError(
            MODEL_IMPORT_FAILED, f"Could not complete Willow Google login: {exc}"
        ) from exc
    session = _session_from_token_payload(
        payload, "Willow Google login returned no session"
    )
    if not session.refresh_token:
        raise ModelError(
            MODEL_IMPORT_FAILED, "Willow Google login returned no refreshable session"
        )
    return session


def login_google_session(*, env: Mapping[str, str] | None = None) -> Path:
    code_verifier = secrets.token_urlsafe(48)
    digest = hashlib.sha256(code_verifier.encode("ascii")).digest()
    code_challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    authorize_url = _google_oauth_url(code_challenge)

    opened = webbrowser.open(authorize_url)
    if not opened:
        print(
            f"Open this Willow login URL in your browser:\n{authorize_url}",
            file=sys.stderr,
        )
    print(
        "After Google login, copy the complete https://willowvoice.com/success-open-app?code=... URL "
        "from the browser address bar and paste it below.",
        file=sys.stderr,
    )
    try:
        # Plain input() (not getpass) so the pasted callback URL is echoed in
        # plaintext and the user can verify it pasted correctly.
        callback_url = input("Callback URL: ").strip()
    except EOFError as exc:
        raise ModelError(
            MODEL_IMPORT_FAILED, "Willow login callback was not provided"
        ) from exc
    session = _exchange_oauth_code(_oauth_callback_code(callback_url), code_verifier)
    destination = session_path(env)
    _write_owned_session(session, destination)
    return destination


def load_session(
    *,
    path: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> WillowSession:
    source = os.environ if env is None else env
    explicit_token = source.get("WILLOW_ACCESS_TOKEN", "").strip()
    if explicit_token:
        user_id = source.get("WILLOW_USER_ID", "").strip() or None
        return WillowSession(explicit_token, user_id)

    resolved_path = resolve_session_path(source) if path is None else path
    try:
        if resolved_path.is_symlink() or not resolved_path.is_file():
            raise FileNotFoundError(resolved_path)
        payload = json.loads(resolved_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ModelError(
            WILLOW_AUTH_REQUIRED,
            f"Willow session required. Run `local-ai-dictation willow-session login` or import a session. Session not found at {resolved_path}",
        ) from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelError(
            MODEL_IMPORT_FAILED,
            f"Could not read Willow session at {resolved_path}: {exc}",
        ) from exc

    found = _find_session(payload)
    if found is None:
        raise ModelError(
            WILLOW_AUTH_REQUIRED,
            f"Willow session at {resolved_path} does not contain an access token; log in again with `local-ai-dictation willow-session login`",
        )
    if path is None and resolved_path == legacy_session_path(source):
        owned = session_path(source)
        _require_refresh_token(found)
        with _session_lock(owned):
            # Another process can have migrated and refreshed since this one read
            # the legacy file; its session is newer than this copy.
            if owned.is_file() and not owned.is_symlink():
                return _read_stored_session(owned)
            _write_owned_session_locked(found, owned)
    return found


def _refresh_session(session: WillowSession) -> WillowSession:
    if not session.refresh_token:
        raise ModelError(
            WILLOW_AUTH_REQUIRED,
            "Willow session expired. Run `local-ai-dictation willow-session login` or import a fresh session.",
        )
    request = Request(
        SUPABASE_TOKEN_URL,
        data=json.dumps({"refresh_token": session.refresh_token}).encode("utf-8"),
        method="POST",
        headers={
            "apikey": SUPABASE_PUBLIC_KEY,
            "Authorization": f"Bearer {SUPABASE_PUBLIC_KEY}",
            "Content-Type": "application/json",
        },
    )
    try:
        with urlopen(request, timeout=8.0) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        if exc.code in (400, 401):
            raise ModelError(
                WILLOW_AUTH_REQUIRED,
                f"Willow session expired. Run `local-ai-dictation willow-session login` ({_http_error_message(exc)})",
            ) from exc
        raise ModelError(
            MODEL_IMPORT_FAILED,
            f"Could not refresh Willow login: {_http_error_message(exc)}",
        ) from exc
    except Exception as exc:
        raise ModelError(
            MODEL_IMPORT_FAILED, f"Could not refresh Willow login: {exc}"
        ) from exc
    return _session_from_token_payload(
        payload, "Willow login refresh returned no session"
    )


def _replace_stored_session(
    value: Any, old_access_token: str, refreshed: WillowSession
) -> tuple[Any, bool]:
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except (json.JSONDecodeError, TypeError):
            return value, False
        updated, changed = _replace_stored_session(decoded, old_access_token, refreshed)
        return (
            (json.dumps(updated, separators=(",", ":")), True)
            if changed
            else (value, False)
        )
    if isinstance(value, list):
        changed = False
        updated_items = []
        for item in value:
            updated, item_changed = _replace_stored_session(
                item, old_access_token, refreshed
            )
            updated_items.append(updated)
            changed = changed or item_changed
        return updated_items, changed
    if not isinstance(value, dict):
        return value, False
    if value.get("access_token") == old_access_token:
        updated = dict(value)
        updated["access_token"] = refreshed.access_token
        if refreshed.refresh_token:
            updated["refresh_token"] = refreshed.refresh_token
        if refreshed.expires_at is not None:
            updated["expires_at"] = refreshed.expires_at
        if refreshed.user_id and isinstance(updated.get("user"), dict):
            updated["user"] = {**updated["user"], "id": refreshed.user_id}
        return updated, True
    changed = False
    updated_mapping = {}
    for key, item in value.items():
        updated, item_changed = _replace_stored_session(
            item, old_access_token, refreshed
        )
        updated_mapping[key] = updated
        changed = changed or item_changed
    return updated_mapping, changed


def _read_stored_session(path: Path) -> WillowSession:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ModelError(
            WILLOW_AUTH_REQUIRED,
            f"Willow session required. Run `local-ai-dictation willow-session login` or import a session. Session not found at {path}",
        ) from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelError(
            MODEL_IMPORT_FAILED, f"Could not read Willow session at {path}: {exc}"
        ) from exc
    found = _find_session(payload)
    if found is None:
        raise ModelError(
            WILLOW_AUTH_REQUIRED,
            f"Willow session at {path} does not contain an access token; log in again with `local-ai-dictation willow-session login`",
        )
    return found


def _persist_refreshed_session(
    path: Path, old_access_token: str, refreshed: WillowSession
) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    updated, changed = _replace_stored_session(payload, old_access_token, refreshed)
    if not changed:
        return
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        temporary_path = Path(handle.name)
        os.chmod(temporary_path, 0o600)
        json.dump(updated, handle, separators=(",", ":"))
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary_path, path)
    os.chmod(path, 0o600)


class WillowProtocol:
    def __init__(self, maximum_message_bytes: int = MAX_MESSAGE_BYTES) -> None:
        if maximum_message_bytes < 256:
            raise ValueError("Message limit is too small")
        self._maximum_message_bytes = maximum_message_bytes
        self._next_sequence = 0
        self._assemblies: dict[str, dict[str, Any]] = {}
        self._buffered_bytes = 0

    def encode(self, key: str, data: Any) -> list[bytes]:
        sequence = self._next_sequence
        self._next_sequence += 1
        packed = msgpack.packb(
            {"seq": sequence, "d": {"key": key, "data": data}}, use_bin_type=True
        )
        if len(packed) <= self._maximum_message_bytes:
            return [packed]

        payload_size = self._maximum_message_bytes - 128
        chunks = [
            packed[offset : offset + payload_size]
            for offset in range(0, len(packed), payload_size)
        ]
        chunk_id = str(uuid4())
        return [
            msgpack.packb(
                {
                    "id": chunk_id,
                    "seq": sequence,
                    "idx": index,
                    "tot": len(chunks),
                    "bin": chunk,
                },
                use_bin_type=True,
            )
            for index, chunk in enumerate(chunks)
        ]

    def accept(self, wire: bytes | bytearray | memoryview) -> dict[str, Any] | None:
        if len(wire) > MAX_MESSAGE_BYTES:
            raise ValueError("Protocol message exceeds safe byte limit")
        decoded = msgpack.unpackb(bytes(wire), raw=False)
        if isinstance(decoded, dict) and isinstance(decoded.get("d"), dict):
            return decoded
        if not isinstance(decoded, dict):
            raise ValueError("Unknown protocol envelope")

        chunk_id = decoded.get("id")
        sequence = decoded.get("seq")
        index = decoded.get("idx")
        total = decoded.get("tot")
        part = decoded.get("bin")
        if not (
            isinstance(chunk_id, str)
            and isinstance(sequence, int)
            and isinstance(index, int)
            and isinstance(total, int)
            and 0 <= index < total <= 1024
            and isinstance(part, bytes)
        ):
            raise ValueError("Invalid chunk metadata")

        if chunk_id not in self._assemblies and len(self._assemblies) >= 16:
            raise ValueError("Too many incomplete chunked messages")
        assembly = self._assemblies.setdefault(
            chunk_id,
            {
                "seq": sequence,
                "total": total,
                "parts": {},
                "bytes": 0,
                "created": time.monotonic(),
            },
        )
        if (
            assembly["seq"] != sequence
            or assembly["total"] != total
            or index in assembly["parts"]
        ):
            removed = self._assemblies.pop(chunk_id, None)
            if removed is not None:
                self._buffered_bytes -= removed["bytes"]
            raise ValueError("Inconsistent or duplicate protocol chunk")
        if (
            assembly["bytes"] + len(part) > MAX_MESSAGE_BYTES
            or self._buffered_bytes + len(part) > MAX_MESSAGE_BYTES
        ):
            removed = self._assemblies.pop(chunk_id, None)
            if removed is not None:
                self._buffered_bytes -= removed["bytes"]
            raise ValueError("Chunked message exceeds safe byte limit")
        assembly["parts"][index] = part
        assembly["bytes"] += len(part)
        self._buffered_bytes += len(part)
        if len(assembly["parts"]) != total:
            return None

        packed = b"".join(assembly["parts"][part_index] for part_index in range(total))
        self._assemblies.pop(chunk_id, None)
        self._buffered_bytes -= assembly["bytes"]
        envelope = msgpack.unpackb(packed, raw=False)
        if (
            not isinstance(envelope, dict)
            or envelope.get("seq") != sequence
            or not isinstance(envelope.get("d"), dict)
        ):
            raise ValueError("Chunk payload is not a matching logical envelope")
        return envelope


@dataclass(frozen=True)
class _Result:
    text: str
    # Action types and text lengths, never text.
    summary: str
    # Willow sent a part that this client cannot read.
    incomplete: bool


def _read_result(envelope: Mapping[str, Any]) -> _Result | None:
    """Return the result in the message; None when it is another message."""
    descriptor = envelope.get("d")
    if not isinstance(descriptor, dict) or descriptor.get("key") not in _RESULT_KEYS:
        return None
    data = descriptor.get("data")
    if isinstance(data, list):
        actions = data
    elif isinstance(data, dict) and isinstance(data.get("actions"), list):
        actions = data["actions"]
    elif (
        isinstance(data, dict)
        and isinstance(data.get("result"), dict)
        and isinstance(data["result"].get("actions"), list)
    ):
        actions = data["result"]["actions"]
    else:
        # An unknown layout counts as one unreadable action.
        actions = [data] if data else []
    texts: list[str] = []
    parts: list[str] = []
    for action in actions:
        fields = action if isinstance(action, dict) else {}
        kind, text = fields.get("type"), fields.get("text")
        if not isinstance(kind, str) or not _LOGGABLE_ACTION_TYPE.fullmatch(kind):
            kind = "unknown"
        part = f"{kind}:{len(text) if isinstance(text, str) else 'no text'}"
        if kind in _TEXT_ACTION_TYPES and isinstance(text, str):
            texts.append(text)
        else:
            part += " (skipped)"
        parts.append(part)
    return _Result(
        text="".join(texts),
        summary=", ".join(parts) or "no actions",
        incomplete=len(texts) < len(actions),
    )


_STREAM_FINISH = object()


class WillowStreamingSession:
    """Streams realtime PCM while capture is still in progress."""

    def __init__(self, engine: "WillowEngine") -> None:
        self._engine = engine
        self._audio_queue: queue.Queue[object] = queue.Queue(
            maxsize=AUDIO_QUEUE_MAX_CHUNKS
        )
        self._cancelled = threading.Event()
        self._ready = threading.Event()
        self._finished = threading.Event()
        self._state_lock = threading.Lock()
        self._socket_lock = threading.Lock()
        self._socket: Any | None = None
        self._finish_requested = False
        self._audio_bytes = 0
        self._next_send_at = 0.0
        # finish() gives up when the worker does not move this in time.
        self._progress_deadline = 0.0
        self._transcript: str | None = None
        self._error: ModelError | None = None
        # One line per result that Willow sent, without its text.
        self.result_log: list[str] = []
        self.filtered_closing = False
        # Set when the text of finish() is known to be incomplete.
        self.warning: str | None = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def wait_ready(self) -> None:
        deadline = time.monotonic() + self._engine._bounded_timeout(
            self._engine._connect_timeout + 1.0
        )
        while not self._ready.is_set():
            if self._cancelled.is_set():
                raise ModelError(
                    MODEL_TRANSCRIBE_FAILED, "Willow streaming session was cancelled"
                )
            if self._finished.is_set():
                self._raise_if_failed()
                raise ModelError(
                    MODEL_TRANSCRIBE_FAILED,
                    "Willow streaming session ended before it was ready",
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.cancel()
                raise ModelError(
                    MODEL_TRANSCRIBE_FAILED,
                    "Timed out preparing Willow streaming session",
                )
            self._ready.wait(timeout=min(0.05, remaining))

    def send_audio(self, pcm: bytes) -> None:
        if not pcm:
            return
        with self._state_lock:
            if self._finish_requested:
                self._raise_if_failed()
                raise RuntimeError("Cannot send Willow audio after finish")
            if self._finished.is_set():
                # The session ended on its own (handshake failure or cancellation)
                # while capture was still feeding it. Drop further audio quietly;
                # the underlying error surfaces through wait_ready()/finish().
                return
            self._audio_bytes += len(pcm)
        self._enqueue(bytes(pcm), deadline=time.monotonic() + AUDIO_QUEUE_PUT_TIMEOUT)

    def ended_while_streaming(self) -> bool:
        """True when a ready session ended before finish() or cancel().

        Willow may close a live session on its own ("Session complete"), and
        the network may drop it. Audio sent after that point is discarded, so
        the caller must send the whole recording to a new session. A handshake
        failure does not count: wait_ready() reports it.
        """
        # finish() and cancel() set _finish_requested under this lock before
        # they end the worker, so holding it keeps their ends out of the answer.
        with self._state_lock:
            return (
                not self._finish_requested
                and self._ready.is_set()
                and self._finished.is_set()
            )

    def finish(self) -> str:
        """Return the text; fail when the session makes no progress.

        Sending takes as long as the audio needs, so there is no total limit
        here; the caller sets one with set_operation_deadline().
        """
        self._progress_deadline = time.monotonic() + (
            SEND_STALL_S
            if self._ready.is_set()
            else self._engine._connect_timeout + self._engine._result_timeout + 2.0
        )
        enqueue_finish = False
        with self._state_lock:
            if not self._finish_requested:
                self._finish_requested = True
                enqueue_finish = True
        if enqueue_finish:
            self._enqueue(_STREAM_FINISH, deadline=self._progress_deadline)
        while not self._finished.wait(timeout=0.05):
            remaining = self._progress_deadline - time.monotonic()
            if self._engine._bounded_timeout(remaining) <= 0:
                self.cancel()
                raise ModelError(
                    MODEL_TRANSCRIBE_FAILED,
                    "Timed out waiting for Willow streaming transcription",
                )
        self._raise_if_failed()
        if self._cancelled.is_set():
            raise ModelError(
                MODEL_TRANSCRIBE_FAILED, "Willow streaming session was cancelled"
            )
        return self._transcript or ""

    def cancel(self) -> None:
        """End the session within 2 * CANCEL_WAIT_S, also when a send is blocked."""
        with self._state_lock:
            self._finish_requested = True
        self._cancelled.set()
        try:
            self._audio_queue.put_nowait(_STREAM_FINISH)
        except queue.Full:
            pass
        with self._socket_lock:
            socket = self._socket
        if socket is None:
            return

        def close() -> None:
            try:
                socket.close()
            except Exception:
                pass

        # close() waits for a send in progress, which can block for minutes on a
        # connection that stopped moving data. Shutting the TCP socket down ends
        # that send. SSLSocket.shutdown() would first drop the encryption, and
        # the blocked send could then go on in plain text.
        threading.Thread(target=close, daemon=True).start()
        if self._finished.wait(timeout=CANCEL_WAIT_S):
            return
        try:
            socket_module.socket.shutdown(socket.socket, socket_module.SHUT_RDWR)
        except OSError:
            pass  # Closed meanwhile.
        self._finished.wait(timeout=CANCEL_WAIT_S)

    def _open_socket_until_cancelled(self) -> Any:
        holder: dict[str, Any] = {}

        def attempt() -> None:
            try:
                opened = self._engine._open_socket()
            except Exception as exc:
                holder["error"] = exc
                return
            if self._cancelled.is_set():
                try:
                    opened.close()
                except Exception:
                    pass
                return
            holder["socket"] = opened

        opener = threading.Thread(target=attempt, daemon=True)
        opener.start()
        while opener.is_alive():
            if self._cancelled.is_set():
                opener.join(timeout=0.05)
                opened = holder.get("socket")
                if opened is not None:
                    try:
                        opened.close()
                    except Exception:
                        pass
                raise ModelError(
                    MODEL_TRANSCRIBE_FAILED, "Willow streaming session was cancelled"
                )
            opener.join(timeout=0.05)
        if "error" in holder:
            raise holder["error"]
        if "socket" not in holder:
            raise ModelError(
                MODEL_TRANSCRIBE_FAILED, "Willow streaming session was cancelled"
            )
        return holder["socket"]

    def _raise_if_failed(self) -> None:
        if self._error is not None:
            raise self._error

    def _enqueue(self, item: object, *, deadline: float) -> None:
        while not self._finished.is_set():
            if self._cancelled.is_set():
                raise ModelError(
                    MODEL_TRANSCRIBE_FAILED, "Willow streaming session was cancelled"
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ModelError(
                    MODEL_TRANSCRIBE_FAILED, "Timed out queueing Willow audio"
                )
            try:
                self._audio_queue.put(item, timeout=min(0.1, remaining))
                return
            except queue.Full:
                continue
        self._raise_if_failed()
        raise RuntimeError("Willow streaming session ended before audio could be sent")

    def _send_audio_packet(
        self, socket: Any, protocol: WillowProtocol, packet: bytes
    ) -> None:
        """Send at most at MAX_SEND_SPEED; time lost is not caught up.

        All audio passes here, so nothing that queued up, for a replay, a slow
        handshake or a stalled network, can reach Willow in a burst.
        """
        self._cancelled.wait(max(0.0, self._next_send_at - time.monotonic()))
        now = time.monotonic()
        self._progress_deadline = now + SEND_STALL_S
        self._engine._send(socket, protocol, "audio_packet", packet)
        self._next_send_at = now + replay_seconds(len(packet))

    def _audio_packets(self) -> Iterator[bytes]:
        pending = bytearray()
        while not self._cancelled.is_set():
            item = self._audio_queue.get()
            if item is _STREAM_FINISH:
                break
            pending.extend(item)
            while len(pending) >= PCM_PACKET_BYTES and not self._cancelled.is_set():
                yield bytes(pending[:PCM_PACKET_BYTES])
                del pending[:PCM_PACKET_BYTES]
        if self._cancelled.is_set():
            return
        if len(pending) % 2:
            raise ValueError("Willow PCM stream ended with an incomplete sample")
        if pending:
            yield bytes(pending)

    def _run(self) -> None:
        try:
            self._engine._ensure_fresh_session()
            socket = self._open_socket_until_cancelled()
            with self._socket_lock:
                self._socket = socket
            with socket:
                if self._cancelled.is_set():
                    return
                protocol = WillowProtocol()
                self._engine._initialize_realtime_socket(socket, protocol)
                self._ready.set()
                if self._engine.detector_error:
                    self.result_log.append(self._engine.detector_error)
                tail = SpeechTail()
                with closing(
                    tail.packets(self._engine._silero, self._audio_packets())
                ) as packets:
                    for packet in packets:
                        if self._cancelled.is_set():
                            return
                        self._send_audio_packet(socket, protocol, packet)
                if self._cancelled.is_set():
                    return
                self._engine._skip_early_results(socket, protocol, self.result_log)
                self._engine._send(socket, protocol, "flush_packet", {})
                # Observed: 1 to 2 s for 361 s of audio. Longer audio gets more.
                result_timeout = self._engine._result_timeout + replay_seconds(
                    self._audio_bytes
                )
                self._progress_deadline = time.monotonic() + result_timeout + 2.0
                result = self._engine._wait_for_result(
                    socket, protocol, result_timeout, self.result_log
                )
                if result.incomplete:
                    self.warning = (
                        "Willow sent a part that could not be read, "
                        "so text may be missing."
                    )
                self.filtered_closing = not result.incomplete and tail.invented_closing(
                    result.text
                )
                self._transcript = "" if self.filtered_closing else result.text
        except ModelError as exc:
            if not self._cancelled.is_set():
                self._error = exc
        except ConnectionClosedOK as exc:
            if not self._cancelled.is_set():
                self._error = ClosedWithoutResultError(
                    MODEL_TRANSCRIBE_FAILED,
                    f"Willow returned no text: it closed the session without a result ({exc})",
                )
        except Exception as exc:
            if not self._cancelled.is_set():
                self._error = _model_error_for_socket_failure(exc)
        finally:
            with self._socket_lock:
                self._socket = None
            self._finished.set()


class WillowEngine:
    def __init__(
        self,
        *,
        access_token: str,
        user_id: str | None = None,
        endpoint: str = PRODUCTION_TRANSCRIBE_URL,
        connect_timeout: float = 10.0,
        result_timeout: float = 15.0,
        refresh_token: str | None = None,
        expires_at: float | None = None,
        session_file: Path | None = None,
    ) -> None:
        if not access_token:
            raise ValueError("A Willow access token is required")
        self._silero: Any = None
        self.detector_error: str | None = None
        self._access_token = access_token
        self._user_id = user_id
        self._endpoint = endpoint
        self._connect_timeout = connect_timeout
        self._result_timeout = result_timeout
        self._refresh_token = refresh_token
        self._expires_at = expires_at
        self._session_file = session_file
        self._operation_deadline: float | None = None

    def set_operation_deadline(self, deadline: float | None) -> None:
        self._operation_deadline = deadline

    def _bounded_timeout(self, configured: float) -> float:
        if self._operation_deadline is None:
            return configured
        remaining = self._operation_deadline - time.monotonic()
        if remaining <= 0:
            return 0.0
        return min(configured, remaining)

    @classmethod
    def from_config(
        cls,
        config: DictationConfig,
        *,
        env: Mapping[str, str] | None = None,
    ) -> "WillowEngine":
        session = load_session(env=env)
        source = os.environ if env is None else env
        return cls(
            access_token=session.access_token,
            user_id=session.user_id,
            endpoint=source.get("WILLOW_TRANSCRIBE_URL", PRODUCTION_TRANSCRIBE_URL),
            refresh_token=session.refresh_token,
            expires_at=session.expires_at,
            session_file=None
            if source.get("WILLOW_ACCESS_TOKEN")
            else resolve_session_path(source),
        )

    def transcribe(self, audio: Sequence[str]) -> list[TranscriptionResult]:
        if not audio:
            return [TranscriptionResult(text="")]
        text = self.transcribe_path(Path(audio[0]))
        # An empty server answer is an error. Only our local filter can
        # deliberately return an empty string from a recording.
        metadata = {"silence_filtered": True} if not text else {}
        return [TranscriptionResult(text=text, metadata=metadata)]

    def transcribe_path(self, path: Path) -> str:
        with wave.open(str(path), "rb") as handle:
            if (
                handle.getnchannels() != 1
                or handle.getsampwidth() != 2
                or handle.getframerate() != 16_000
            ):
                raise ValueError(
                    "Willow requires 16 kHz mono signed 16-bit PCM WAV input"
                )
            pcm = handle.readframes(handle.getnframes())
        return self.transcribe_pcm(pcm)

    def transcribe_pcm(self, pcm: bytes) -> str:
        session = self.start_streaming()
        session.send_audio(pcm)
        text = session.finish()
        if not text and not session.filtered_closing:
            raise NoTextError(MODEL_TRANSCRIBE_FAILED, "Willow returned no text")
        if session.warning is not None:
            print(session.warning, "; ".join(session.result_log), file=sys.stderr)
        return text

    def start_streaming(self) -> WillowStreamingSession:
        return WillowStreamingSession(self)

    def _open_socket(self):
        query = {
            "interactionID": str(uuid4()),
            "client": "linux",
            "protocol_version": "3",
        }
        if self._user_id:
            query["userID"] = self._user_id
        endpoint = (
            f"{self._endpoint}{'&' if '?' in self._endpoint else '?'}{urlencode(query)}"
        )
        open_timeout = self._bounded_timeout(self._connect_timeout)
        if open_timeout <= 0:
            raise ModelError(
                MODEL_TRANSCRIBE_FAILED, "Timed out preparing Willow streaming session"
            )
        connection = connect(
            endpoint,
            additional_headers={"Authorization": f"Bearer {self._access_token}"},
            open_timeout=open_timeout,
            close_timeout=0.5,
        )
        connection.socket.setsockopt(
            socket_module.SOL_SOCKET, socket_module.SO_SNDBUF, SEND_BUFFER_BYTES
        )
        return connection

    def _initialize_realtime_socket(
        self, socket: Any, protocol: WillowProtocol
    ) -> None:
        self._send(socket, protocol, "health_packet", {})
        self._wait_for(
            socket,
            protocol,
            "health_packet",
            self._bounded_timeout(self._connect_timeout),
        )
        for key, data in (
            ("selected_languages", []),
            ("glossary", []),
            ("type", {"type": "realtime"}),
            ("llm_type", "normal"),
            ("user_preferences", {"style_matching": {}, "scribe_style_matching": {}}),
            ("assistant_enabled", False),
            ("force_assistant", False),
            ("smart_insertion_enabled", False),
            ("press_enter_enabled", False),
        ):
            self._send(socket, protocol, key, data)

    @staticmethod
    def _needs_refresh(expires_at: float | None) -> bool:
        return expires_at is not None and expires_at <= time.time() + 60

    def _adopt(self, session: WillowSession) -> None:
        self._access_token = session.access_token
        self._user_id = session.user_id or self._user_id
        self._refresh_token = session.refresh_token
        self._expires_at = session.expires_at

    def _refresh_in_memory(self) -> WillowSession:
        refreshed = _refresh_session(
            WillowSession(
                access_token=self._access_token,
                user_id=self._user_id,
                refresh_token=self._refresh_token,
                expires_at=self._expires_at,
            )
        )
        self._adopt(refreshed)
        return refreshed

    def _ensure_fresh_session(self) -> None:
        if not self._needs_refresh(self._expires_at):
            return
        if self._session_file is None:
            self._refresh_in_memory()
            return
        # A refresh starts from the session saved last (see _session_lock): a
        # process that finds a newer session there (another process refreshed, or
        # a new login) adopts it instead of reusing its own refresh token.
        with _session_lock(self._session_file):
            stored = _read_stored_session(self._session_file)
            if stored.access_token != self._access_token:
                self._adopt(stored)
                if not self._needs_refresh(self._expires_at):
                    return
            previous_token = self._access_token
            refreshed = self._refresh_in_memory()
            _persist_refreshed_session(self._session_file, previous_token, refreshed)

    @staticmethod
    def _send(socket: Any, protocol: WillowProtocol, key: str, data: Any) -> None:
        for wire in protocol.encode(key, data):
            socket.send(wire)

    @staticmethod
    def _receive(
        socket: Any, protocol: WillowProtocol, timeout: float
    ) -> dict[str, Any]:
        while True:
            wire = socket.recv(timeout=timeout)
            if isinstance(wire, str):
                raise ValueError("Willow sent a non-binary websocket message")
            envelope = protocol.accept(wire)
            if envelope is not None:
                return envelope

    def _wait_for(
        self, socket: Any, protocol: WillowProtocol, key: str, timeout: float
    ) -> dict[str, Any]:
        while True:
            envelope = self._receive(socket, protocol, timeout)
            if self._message_key(envelope) == key:
                return envelope

    @staticmethod
    def _message_key(envelope: Mapping[str, Any]) -> Any:
        """Return the message's key; raise when it reports an error."""
        descriptor = envelope.get("d", {})
        if descriptor.get("key") == "error":
            raise ModelError(
                MODEL_TRANSCRIBE_FAILED,
                f"Willow protocol error: {descriptor.get('data')}",
            )
        return descriptor.get("key")

    def _skip_early_results(
        self, socket: Any, protocol: WillowProtocol, log: list[str]
    ) -> None:
        """Drop results that came before the flush: they miss the last audio."""
        while True:
            try:
                envelope = self._receive(socket, protocol, 0)
            except TimeoutError:
                return
            self._message_key(envelope)
            result = _read_result(envelope)
            if result is not None:
                log.append(f"{result.summary}; dropped, it came before the end")

    def _wait_for_result(
        self, socket: Any, protocol: WillowProtocol, timeout: float, log: list[str]
    ) -> _Result:
        empty_result = False
        incomplete = False
        while True:
            try:
                envelope = self._receive(socket, protocol, timeout)
            except (ConnectionClosedOK, TimeoutError) as exc:
                if incomplete:
                    raise ModelError(
                        MODEL_TRANSCRIBE_FAILED,
                        "Willow sent a result that could not be read",
                    ) from exc
                if empty_result:
                    raise NoTextError(
                        MODEL_TRANSCRIBE_FAILED,
                        "Willow returned no text: it sent an empty result",
                    ) from exc
                raise
            self._message_key(envelope)
            result = _read_result(envelope)
            if result is None:
                continue
            log.append(result.summary)
            incomplete = incomplete or result.incomplete
            if result.text.strip():
                return replace(result, incomplete=incomplete)
            empty_result = True


def load_engine(config: DictationConfig) -> WillowEngine:
    engine = WillowEngine.from_config(config)
    try:
        engine._silero = load_silero()
    except Exception as exc:
        # A missing optional detector must not prevent dictation.
        engine.detector_error = f"Willow speech detection unavailable: {exc}"
        print(engine.detector_error, file=sys.stderr)
    return engine


def transcribe_wav(engine: WillowEngine, path: str | Path) -> TranscriptionResult:
    try:
        (result,) = engine.transcribe([str(path)])
    except ModelError:
        raise
    except Exception as exc:
        raise ModelError(MODEL_TRANSCRIBE_FAILED, str(exc)) from exc
    return replace(
        result,
        device="cloud",
        metadata={
            **result.metadata,
            "backend": "willow",
            "model": "Automatic (server-selected Frontier Mini or Frontier Pro)",
        },
    )


def check_model_cache(env: Mapping[str, str] | None = None) -> dict[str, Any]:
    try:
        session = load_session(env=env)
        if (
            session.expires_at is not None
            and session.expires_at <= time.time() + 60
            and not session.refresh_token
        ):
            raise ModelError(
                WILLOW_AUTH_REQUIRED,
                "Willow session expired. Run `local-ai-dictation willow-session login` or import a fresh session.",
            )
        ready = True
        error = None
    except ModelError as exc:
        ready = False
        error = str(exc)
    return {
        "checked": True,
        "cache_present": None,
        "cache_path": None,
        "model_id": "willow/frontier-auto",
        "import_ready": ready,
        "import_error": error,
        "detail": "Willow cloud session is ready"
        if ready
        else "Willow cloud login is required",
    }
