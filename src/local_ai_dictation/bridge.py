"""Opt-in localhost bridge for controlling AI Dictation from a desktop app."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import asdict
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Mapping
from urllib.parse import parse_qs, urlparse

from local_ai_dictation.audio import (
    has_probable_speech,
    list_input_devices,
    resample_pcm16_mono,
)
from local_ai_dictation.backend_state import (
    BACKEND_LABELS,
    MODEL_ENGINE_BACKENDS,
    get_backend,
)
from local_ai_dictation.capture_keep_ready import CaptureKeepReady
from local_ai_dictation.dictation import (
    _load_model,
    _load_runtime_dependencies,
    _transcribe_once,
    capture_sample_rate_for,
    record_audio_interruptible,
    save_audio,
)
from local_ai_dictation.doctor import collect_doctor_report
from local_ai_dictation.errors import (
    MODEL_TRANSCRIBE_FAILED,
    WILLOW_AUTH_REQUIRED,
    ModelError,
    NoTextError,
)
from local_ai_dictation.output import copy_transcript_to_clipboard, render_transcription
from local_ai_dictation.recordings import (
    BLANK,
    DELIVERED,
    UNRESOLVED,
    Recording,
    recordings_dir,
)
from local_ai_dictation.types import DictationConfig, TranscriptionResult

BRIDGE_SCHEMA_VERSION = 1
DEFAULT_E2E_TRANSCRIPT = "AI Dictation deterministic E2E transcript"
DIAGNOSTIC_RAW_FILENAME = "last-capture-raw.wav"
DIAGNOSTIC_MODEL_INPUT_FILENAME = "last-capture-16k.wav"
HYPRCTL_TIMEOUT_SECONDS = 0.25
WILLOW_STREAMING_RETRY_LIMIT = 2
WILLOW_STREAMING_RETRY_DELAYS_S = (1.0, 2.0)
# Time to transcribe after the stop, plus WILLOW_REPLAYS_ALLOWED times the time
# that sending the whole recording again takes (willow.replay_seconds). Three
# leave room for one full replay also when the live session failed as late as it
# can: its own wait for the result grows by one.
WILLOW_FINALIZE_DEADLINE_S = 20.0
WILLOW_REPLAYS_ALLOWED = 3
# A retry starts only when this much time is left besides its replay.
WILLOW_REPLAY_MARGIN_S = 3.0
# Time that a local model may take for each second of audio, on top of the stop
# wait. It only ends a model that hangs: the slowest one measured, Whisper on the
# CPU, needed 0.72 s.
LOCAL_WAIT_PER_AUDIO_SECOND = 3.0
# How long stop_session waits for the session to finish before it reports a
# timeout and abandons the session. The time for Willow's replays or for the
# local model comes on top (_transcription_wait_s), so a long recording can take
# longer than a client waits for one answer. The clients then ask for the state
# until it is no longer "transcribing": local-ai-dictation-toggle.sh and
# desktop.run_bridge_toggle_command.
SESSION_STOP_WAIT_S = 30.0
# How long shutdown waits for the session worker before it leaves it to exit
# with the process.
SHUTDOWN_JOIN_S = 5.0
_WILLOW_RETRYABLE_MARKERS = (
    "handshake",
    "timed out",
    "connection",
    "network",
    "close frame",
    "eof",
    "reset",
    "ssl",
    "broken pipe",
    "refused",
    "unreachable",
    "name or service not known",
    "name resolution",
    "getaddrinfo",
    "nodename nor servname",
)
_WILLOW_AUTH_REJECTION_MARKERS = (
    "http 401",
    "http 403",
    "unauthorized",
    "invalid refresh token",
)


# Paste shortcuts by window class. The Waybar status script keeps a standalone
# copy of the defaults, the parser and the lookup; change both together.
PASTE_SHORTCUTS_ENV = "LOCAL_AI_DICTATION_PASTE_SHORTCUTS"
_PASTE_MODIFIERS = frozenset({"CTRL", "SHIFT", "ALT", "SUPER"})
# Terminals paste text with Ctrl+Shift+V (herdr binds Ctrl+V to image-only
# paste). Emacs scrolls on Ctrl+V and yanks the clipboard on Shift+Insert.
DEFAULT_PASTE_SHORTCUTS = (
    "com.mitchellh.ghostty=CTRL+SHIFT+V,"
    "herdr-app=CTRL+SHIFT+V,"
    "kitty=CTRL+SHIFT+V,"
    "Alacritty=CTRL+SHIFT+V,"
    "foot=CTRL+SHIFT+V,"
    "footclient=CTRL+SHIFT+V,"
    "org.wezfurlong.wezterm=CTRL+SHIFT+V,"
    "org.kde.konsole=CTRL+SHIFT+V,"
    "org.gnome.Terminal=CTRL+SHIFT+V,"
    "org.gnome.Ptyxis=CTRL+SHIFT+V,"
    "emacs=SHIFT+Insert"
)

PasteShortcut = tuple[tuple[str, ...], str]


def parse_paste_shortcuts(value: str) -> list[tuple[str, PasteShortcut]]:
    """Parse `CLASS=MODS+KEY` entries separated by commas.

    CLASS matches a Hyprland window class without regard to case; a trailing
    `*` matches every class with that prefix. MODS are CTRL, SHIFT, ALT or
    SUPER; KEY is an XKB key name such as V or Insert.
    """
    entries: list[tuple[str, PasteShortcut]] = []
    for raw_entry in value.split(","):
        entry = raw_entry.strip()
        if not entry:
            continue
        pattern, separator, shortcut = entry.partition("=")
        parts = [part.strip() for part in shortcut.split("+")]
        mods = tuple(part.upper() for part in parts[:-1])
        key = parts[-1]
        if (
            not separator
            or not pattern.strip()
            or not key
            or any(mod not in _PASTE_MODIFIERS for mod in mods)
        ):
            raise ValueError(
                f"Invalid paste shortcut {entry!r} in {PASTE_SHORTCUTS_ENV}: "
                "expected CLASS=MODS+KEY with MODS from CTRL, SHIFT, ALT, SUPER"
            )
        entries.append((pattern.strip().casefold(), (mods, key)))
    return entries


_DEFAULT_PASTE_SHORTCUT_ENTRIES = parse_paste_shortcuts(DEFAULT_PASTE_SHORTCUTS)


def _paste_shortcut(
    window_class: str, entries: list[tuple[str, PasteShortcut]]
) -> PasteShortcut:
    folded = window_class.casefold()
    for pattern, shortcut in entries:
        if pattern.endswith("*"):
            if folded.startswith(pattern[:-1]):
                return shortcut
        elif folded == pattern:
            return shortcut
    return ("CTRL",), "V"


def _hyprland_paste_command(
    hyprctl: str, *, shortcut: PasteShortcut, lua: bool
) -> list[str]:
    mods, key = shortcut
    # Hyprland 0.56 fixes the config manager per compositor start. The Lua
    # manager (hyprland.lua) evaluates `hyprctl dispatch` arguments as a Lua
    # dispatcher and rejects legacy dispatcher syntax.
    if lua:
        lua_mods = " + ".join(mods)
        return [
            hyprctl,
            "dispatch",
            f'hl.dsp.send_shortcut({{ mods = "{lua_mods}", key = "{key}", window = "activewindow" }})',
        ]
    legacy_mods = " ".join(mods)
    return [hyprctl, "dispatch", "sendshortcut", f"{legacy_mods},{key},activewindow"]


def _build_hyprland_paste_notifier(env: Mapping[str, str]) -> Callable[[], bool] | None:
    enabled = str(env.get("LOCAL_AI_DICTATION_HYPRLAND_PASTE", "")).strip().lower()
    hyprctl = shutil.which("hyprctl")
    if enabled not in {"1", "true", "yes", "on"} or hyprctl is None:
        return None
    # User entries come first, so they override the defaults.
    shortcut_entries = [
        *parse_paste_shortcuts(str(env.get(PASTE_SHORTCUTS_ENV, ""))),
        *_DEFAULT_PASTE_SHORTCUT_ENTRIES,
    ]

    def _paste() -> bool:
        try:
            active_window = subprocess.run(
                [hyprctl, "-j", "activewindow"],
                capture_output=True,
                text=True,
                timeout=HYPRCTL_TIMEOUT_SECONDS,
                check=False,
            )
            window = (
                json.loads(active_window.stdout)
                if active_window.returncode == 0
                else {}
            )
            window_class = (
                str(window.get("class") or "") if isinstance(window, dict) else ""
            )
            # Only the Lua manager answers "ok" to eval; the legacy manager
            # rejects eval with an error message.
            manager_probe = subprocess.run(
                [hyprctl, "eval", "return 1"],
                capture_output=True,
                text=True,
                timeout=HYPRCTL_TIMEOUT_SECONDS,
                check=False,
            )
            lua = manager_probe.stdout.strip() == "ok"
            dispatched = subprocess.run(
                _hyprland_paste_command(
                    hyprctl,
                    shortcut=_paste_shortcut(window_class, shortcut_entries),
                    lua=lua,
                ),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=HYPRCTL_TIMEOUT_SECONDS,
                check=False,
            )
            return dispatched.returncode == 0
        except (OSError, json.JSONDecodeError, subprocess.TimeoutExpired):
            return False

    return _paste


def _build_status_notifier(env: Mapping[str, str]) -> Callable[[], None] | None:
    raw_signal = str(env.get("LOCAL_AI_DICTATION_WAYBAR_SIGNAL", "")).strip()
    if not raw_signal:
        return None
    if not raw_signal.isdigit():
        return None

    process_name = (
        str(env.get("LOCAL_AI_DICTATION_WAYBAR_PROCESS", "waybar")).strip() or "waybar"
    )

    def _notify() -> None:
        def _signal_waybar() -> None:
            subprocess.run(
                ["pkill", f"-RTMIN+{raw_signal}", process_name],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )

        threading.Thread(target=_signal_waybar, daemon=True).start()

    return _notify


class BridgeStateError(RuntimeError):
    """Raised when a bridge request is invalid for the current session state."""


class _DiagnosticStream:
    def __init__(self, controller: "DictationBridgeController") -> None:
        self._controller = controller

    def write(self, text: str) -> int:
        normalized = text.replace("\x1b[2K", "").replace("\r", "\n")
        if "Loading model" in normalized:
            self._controller._append_diagnostic("⏳ Loading model")
            return len(text)
        if "Generating" in normalized:
            self._controller._append_diagnostic("🤖 Generating...")
            return len(text)
        for line in normalized.splitlines():
            stripped = line.strip()
            if stripped:
                self._controller._append_diagnostic(stripped)
        return len(text)

    def flush(self) -> None:
        return None


class DictationBridgeController:
    def __init__(
        self,
        *,
        backend: str = "whisper",
        cpu: bool = False,
        input_device: int | str | None = None,
        vad: bool = False,
        max_silence_ms: int = 1200,
        min_speech_ms: int = 300,
        vad_mode: int = 2,
        debug: bool = False,
        log_file: str = "transcriber.debug.log",
        clipboard: bool = True,
        transcript_timeout: float = 300.0,
        stderr_tail_limit: int = 200,
        e2e_mode: bool = False,
        e2e_transcript: str = DEFAULT_E2E_TRANSCRIPT,
        e2e_start_delay_ms: int = 0,
        e2e_stop_delay_ms: int = 0,
        status_notifier: Callable[[], None] | None = None,
        paste_notifier: Callable[[], bool] | None = None,
        retain_audio: bool = False,
        diagnostic_audio_dir: Path | None = None,
        recordings_directory: Path | None = None,
        runtime_loader: Callable[
            ..., tuple[Any, Any, Any, Any]
        ] = _load_runtime_dependencies,
        model_loader: Callable[..., tuple[Any, bool, float, float]] = _load_model,
        recorder: Callable[..., bytes | None] = record_audio_interruptible,
        transcriber: Callable[
            ..., tuple[TranscriptionResult, str, float, float]
        ] = _transcribe_once,
    ) -> None:
        self.backend = backend
        self.cpu = cpu
        self.input_device = input_device
        self.vad = vad
        self.max_silence_ms = max_silence_ms
        self.min_speech_ms = min_speech_ms
        self.vad_mode = vad_mode
        self.debug = debug
        self.log_file = log_file
        self.clipboard = clipboard
        self._transcript_timeout = transcript_timeout
        self._stderr_tail_limit = stderr_tail_limit
        self._e2e_mode = e2e_mode
        self._e2e_transcript = e2e_transcript
        self._e2e_start_delay_ms = max(0, e2e_start_delay_ms)
        self._e2e_stop_delay_ms = max(0, e2e_stop_delay_ms)
        self._status_notifier = status_notifier
        self._paste_notifier = paste_notifier
        self._retain_audio = retain_audio
        self._diagnostic_audio_dir = diagnostic_audio_dir or (
            Path(
                os.environ.get("XDG_STATE_HOME", str(Path.home() / ".local" / "state"))
            )
            / "local-ai-dictation"
            / "diagnostic-audio"
        )
        self._recordings_dir = recordings_directory or recordings_dir()
        self._runtime_loader = runtime_loader
        self._model_loader = model_loader
        self._recorder = recorder
        self._transcriber = transcriber

        self._lock = threading.RLock()
        self._event_condition = threading.Condition(self._lock)
        self._event_version = 0
        self._runtime_ready = threading.Event()
        self._session_finished = threading.Event()
        # Set when stop_session reported a timeout or shutdown began: from then
        # on the session's worker changes no state and delivers nothing (see
        # _session_live_locked). Set by the worker once it starts delivering:
        # stop then waits for the delivery instead of reporting a timeout.
        self._session_abandoned = False
        self._session_delivering = False
        self._stop_requested = threading.Event()
        self._shutdown_requested = threading.Event()
        self._session_thread: threading.Thread | None = None
        self._active_streaming_session: Any | None = None
        # Audio of the current or last session. Its methods can report through
        # _append_diagnostic, so do not call them with self._lock held.
        self._recording = Recording(self._recordings_dir, self._append_diagnostic)
        # Time beyond SESSION_STOP_WAIT_S that the current audio may take.
        self._transcription_wait_s = 0.0
        self._state = "stopped"
        self._started_at: float | None = None
        self._recording_started_at: float | None = None
        self._last_completed_at: float | None = None
        self._clipboard_copied_at: float | None = None
        self._paste_dispatched_at: float | None = None
        self._last_transcript: dict[str, Any] | None = None
        self._last_error: str | None = None
        self._last_error_code: str | None = None
        # A session failed before the user stopped it, so no request has
        # returned the error yet. The next stop or toggle returns it.
        self._error_unseen = False
        self._stderr_tail: list[str] = []
        self._history: list[dict[str, Any]] = []

        self._runtime_module: Any | None = None
        self._pyaudio_module: Any | None = None
        self._pyperclip_module: Any | None = None
        self._torch_module: Any | None = None
        self._model: Any | None = None
        self._model_loaded = self._e2e_mode
        self._model_loading = False
        self._warmup_thread: threading.Thread | None = None
        self._diagnostic_stream = _DiagnosticStream(self)

        if self._e2e_mode:
            self._append_diagnostic("Deterministic E2E bridge mode enabled")

    def _notify_status(self) -> None:
        with self._lock:
            self._event_version += 1
            self._event_condition.notify_all()
        if self._status_notifier is None:
            return
        try:
            self._status_notifier()
        except Exception:
            return

    def _append_diagnostic(self, text: str) -> None:
        should_echo = False
        should_notify = False
        with self._lock:
            if not text:
                return
            if (
                text != "🎤 Recording..."
                and self._stderr_tail
                and self._stderr_tail[-1] == text
            ):
                return
            self._stderr_tail.append(text)
            should_echo = True
            if len(self._stderr_tail) > self._stderr_tail_limit:
                self._stderr_tail = self._stderr_tail[-self._stderr_tail_limit :]
            if (
                text == "🎤 Recording..."
                and self._state == "starting"
                and self._session_live_locked()
                and not self._stop_requested.is_set()
            ):
                self._recording_started_at = time.time()
                self._state = "recording"
                should_notify = True
        if should_echo:
            print(text, file=sys.stdout, flush=True)
        if should_notify:
            self._notify_status()

    def _config(self) -> DictationConfig:
        return DictationConfig(
            backend=self.backend,
            cpu=self.cpu,
            input_device=self.input_device,
            vad=self.vad,
            max_silence_ms=self.max_silence_ms,
            min_speech_ms=self.min_speech_ms,
            vad_mode=self.vad_mode,
            format="json",
            output_file=None,
            clipboard=self.clipboard,
            debug=self.debug,
            log_file=self.log_file,
            list_devices=False,
        )

    def _ensure_runtime_loaded(self) -> None:
        if self._e2e_mode or self._runtime_ready.is_set():
            return
        self._append_diagnostic("Starting...")
        runtime_module, pyaudio_module, pyperclip_module, torch_module = (
            self._runtime_loader(self.backend, self.debug)
        )
        self._runtime_module = runtime_module
        self._pyaudio_module = pyaudio_module
        self._pyperclip_module = pyperclip_module
        self._torch_module = torch_module
        self._runtime_ready.set()

    def _ensure_model_loaded(self, config: DictationConfig) -> None:
        if self._e2e_mode or self._model_loaded:
            return
        if self._runtime_module is None or self._torch_module is None:
            raise RuntimeError("Bridge runtime dependencies are not loaded")
        model, _use_cuda, _load_start, _load_end = self._model_loader(
            config,
            self._runtime_module,
            self._torch_module,
            status_stream=self._diagnostic_stream,
        )
        self._model = model
        self._model_loaded = True
        self._notify_status()

    def _warmup_worker(self) -> None:
        try:
            config = self._config()
            self._ensure_runtime_loaded()
            if self._shutdown_requested.is_set():
                return
            self._ensure_model_loaded(config)
            if self._shutdown_requested.is_set() or self._model is None:
                return

            if self.backend == "whisper":
                from local_ai_dictation.whisper import warmup as warmup_model
            elif self.backend in MODEL_ENGINE_BACKENDS:
                from local_ai_dictation.model import warmup as warmup_model
            else:
                return

            self._append_diagnostic("Warming model")
            warmup_model(self._model)
        except ModelError as exc:
            with self._lock:
                self._last_error = str(exc)
                self._last_error_code = exc.code
        except Exception as exc:  # pragma: no cover - defensive warmup guard
            with self._lock:
                self._last_error = str(exc)
                self._last_error_code = None
        finally:
            with self._lock:
                self._model_loading = False
            self._notify_status()

    def start_model_warmup(self) -> None:
        with self._lock:
            if self._e2e_mode or self._model_loaded or self._model_loading:
                return
            self._model_loading = True
            self._last_error = None
            self._last_error_code = None
            self._warmup_thread = threading.Thread(
                target=self._warmup_worker, daemon=True
            )
            self._warmup_thread.start()
        self._notify_status()

    def _session_live_locked(self) -> bool:
        """True while the session's worker may still change the bridge's state.

        Call with the lock held, and make the change under that same lock.
        """
        return not self._session_abandoned

    def _set_session_state_unless_abandoned(self, state: str) -> bool:
        with self._lock:
            if not self._session_live_locked():
                return False
            self._state = state
        self._notify_status()
        return True

    def _set_session_error_unless_abandoned(
        self, message: str, code: str | None
    ) -> None:
        with self._lock:
            if not self._session_live_locked():
                return
            self._last_error = message
            self._last_error_code = code
            self._error_unseen = not self._stop_requested.is_set()
            self._state = "error"
            self._started_at = None
        self._notify_status()

    def _set_session_stopped_unless_abandoned(self) -> None:
        with self._lock:
            if not self._session_live_locked():
                return
            self._state = "stopped"
            self._started_at = None
        self._notify_status()

    def _complete_session(self, transcription: TranscriptionResult) -> bool:
        """Store the result in the history; False when the session is abandoned."""
        payload = json.loads(render_transcription(transcription, "json"))
        completed_at = time.time()
        history_item = {
            "id": f"tx-{int(completed_at * 1000)}",
            "completed_at": completed_at,
            "payload": payload,
        }
        with self._lock:
            if not self._session_live_locked():
                return False
            self._last_transcript = payload
            self._last_completed_at = completed_at
            self._last_error = None
            self._last_error_code = None
            self._state = "idle"
            self._started_at = None
            self._history.append(history_item)
        self._notify_status()
        return True

    def _complete_cancelled_before_recording(self) -> None:
        should_notify = False
        with self._lock:
            if not self._session_live_locked():
                return
            if self._last_transcript and self._last_transcript.get("metadata", {}).get(
                "cancelled_before_recording"
            ):
                self._state = "idle"
                self._started_at = None
                self._last_error = None
                self._last_error_code = None
                should_notify = True
        if should_notify:
            self._notify_status()
            return
        self._complete_session(
            TranscriptionResult(
                text="",
                metadata={"cancelled_before_recording": True},
            )
        )

    def _copy_to_clipboard(self, transcription: TranscriptionResult) -> bool:
        if (
            not self.clipboard
            or self._pyperclip_module is None
            or not transcription.text.strip()
        ):
            return False
        warning = copy_transcript_to_clipboard(transcription, self._pyperclip_module)
        if warning is not None:
            self._append_diagnostic(f"Clipboard warning: {warning}")
            return False
        with self._lock:
            self._clipboard_copied_at = time.time()
        return True

    def _dispatch_paste(self, transcription: TranscriptionResult) -> bool:
        if self._paste_notifier is None:
            return False
        try:
            dispatched = self._paste_notifier()
        except Exception:
            return False
        if not dispatched:
            return False
        with self._lock:
            self._paste_dispatched_at = time.time()
        return True

    def _wait_for_e2e_delay(self, delay_ms: int) -> bool:
        if delay_ms <= 0:
            return not (
                self._stop_requested.is_set() or self._shutdown_requested.is_set()
            )
        deadline = time.monotonic() + (delay_ms / 1000.0)
        while time.monotonic() < deadline:
            if self._stop_requested.is_set() or self._shutdown_requested.is_set():
                return False
            time.sleep(0.01)
        return not (self._stop_requested.is_set() or self._shutdown_requested.is_set())

    def _run_e2e_session(self) -> None:
        if not self._wait_for_e2e_delay(self._e2e_start_delay_ms):
            self._complete_cancelled_before_recording()
            return

        self._append_diagnostic("🎤 Recording...")
        if not self._set_session_state_unless_abandoned("recording"):
            return

        while (
            not self._stop_requested.is_set() and not self._shutdown_requested.is_set()
        ):
            time.sleep(0.01)

        if self._shutdown_requested.is_set():
            self._set_session_stopped_unless_abandoned()
            return

        if not self._set_session_state_unless_abandoned("transcribing"):
            return
        self._append_diagnostic("🤖 Generating...")

        if not self._wait_for_e2e_delay(self._e2e_stop_delay_ms):
            if self._shutdown_requested.is_set():
                self._set_session_stopped_unless_abandoned()
                return

        if self.clipboard:
            with self._lock:
                if not self._session_live_locked():
                    return
                self._clipboard_copied_at = time.time()

        self._complete_session(
            TranscriptionResult(
                text=self._e2e_transcript,
                device="e2e",
                metadata={"e2e_mode": True},
            )
        )

    def _stopped_before_ready(self) -> bool:
        # The first sample and a second keypress can race. Whichever wins
        # under the lock decides whether the recording may be delivered.
        with self._lock:
            return self._stop_requested.is_set() and self._recording_started_at is None

    def _close_recording(
        self, recording: Recording, outcome: str, group: str | None
    ) -> None:
        """File or delete the session's audio and log how the session ended."""
        with self._lock:
            abandoned = self._session_abandoned
        if abandoned and group in {BLANK, UNRESOLVED}:
            group = UNRESOLVED
            outcome = (
                "shutdown" if self._shutdown_requested.is_set() else "stop_timeout"
            )
        if not recording.close(group):
            return
        finished_at = datetime.now().astimezone().isoformat(timespec="seconds")
        line = (
            f"Session result: time={finished_at} backend={self.backend} "
            f"{recording.describe()} outcome={outcome} attempts={recording.attempts}"
        )
        notice = recording.notice() if group is not None else None
        self._append_diagnostic(f"{line}. {notice}" if notice else line)

    @staticmethod
    def _with_recording_notice(message: str, recording: Recording) -> str:
        notice = recording.notice()
        return f"{message.rstrip('.')}. {notice}" if notice else message

    def _require_text(self, text: str) -> None:
        # Audio that passed the speech check must give text; a blank result
        # reported as success would lose the dictation unnoticed.
        if not text.strip():
            raise NoTextError(
                MODEL_TRANSCRIBE_FAILED,
                f"{BACKEND_LABELS[self.backend]} returned no text",
            )

    def _session_worker(self) -> None:
        config = self._config()
        recording = self._recording
        temp_path: str | None = None
        streaming_session: Any | None = None
        outcome = "error"
        # Where the recording goes; None when there is nothing worth keeping.
        group: str | None = UNRESOLVED
        try:
            if self._e2e_mode:
                self._run_e2e_session()
                outcome, group = "e2e", None
                return

            self._ensure_runtime_loaded()
            if self._stop_requested.is_set() or self._shutdown_requested.is_set():
                self._complete_cancelled_before_recording()
                outcome, group = "cancelled", None
                return

            self._ensure_model_loaded(config)
            if self._stop_requested.is_set() or self._shutdown_requested.is_set():
                self._complete_cancelled_before_recording()
                outcome, group = "cancelled", None
                return

            if self._pyaudio_module is None:
                raise RuntimeError("PyAudio runtime is unavailable")

            if self._model is None:
                raise RuntimeError("Model is not loaded")

            start_streaming = getattr(self._model, "start_streaming", None)
            if config.backend in {"whisper", "willow"} and callable(start_streaming):
                capture_sample_rate = 16000
                # The microphone opens immediately. Streaming backends buffer
                # incoming PCM internally while their readiness completes in the
                # background (Willow's TLS + protocol handshake, Whisper's
                # warmup), so capture must never block on wait_ready(). Blocking
                # here is what previously dropped the first ~2s of speech.
                streaming_session = start_streaming()
                with self._lock:
                    self._active_streaming_session = streaming_session
            else:
                capture_sample_rate = capture_sample_rate_for(
                    config, self._pyaudio_module
                )

            if self._stop_requested.is_set() or self._shutdown_requested.is_set():
                if streaming_session is not None:
                    streaming_session.cancel()
                self._complete_cancelled_before_recording()
                outcome, group = "cancelled", None
                return

            # The recorder announces readiness when it receives real samples.
            session_ended = getattr(
                streaming_session, "ended_while_streaming", lambda: False
            )
            live_session_lost = False

            def on_audio_chunk(data: bytes) -> None:
                nonlocal live_session_lost
                if self._stopped_before_ready():
                    return
                recording.write(data, capture_sample_rate)
                if streaming_session is None or live_session_lost:
                    return
                if session_ended():
                    live_session_lost = True
                    self._append_diagnostic(
                        "Willow ended the session; recording continues"
                    )
                    return
                try:
                    streaming_session.send_audio(data)
                except Exception as exc:
                    # Willow gets the whole recording again after the stop.
                    if config.backend != "willow":
                        raise
                    live_session_lost = True
                    self._append_diagnostic(
                        f"Willow stopped taking audio; recording continues: {exc}"
                    )

            audio_data = self._recorder(
                config,
                self._pyaudio_module,
                sample_rate=capture_sample_rate,
                stop_requested=lambda: (
                    self._stop_requested.is_set() or self._shutdown_requested.is_set()
                ),
                status_stream=self._diagnostic_stream,
                on_audio_chunk=on_audio_chunk,
            )

            if self._shutdown_requested.is_set():
                self._set_session_stopped_unless_abandoned()
                return

            if not audio_data or self._stopped_before_ready():
                self._complete_cancelled_before_recording()
                outcome, group = "cancelled", None
                return

            if self._retain_audio and len(audio_data) % 2 == 0:
                self._save_diagnostic_audio(
                    audio_data,
                    self._diagnostic_audio_dir / DIAGNOSTIC_RAW_FILENAME,
                    capture_sample_rate,
                )

            # A recorder that returns after the stop timed out must not start
            # an inference for a session that nobody waits for.
            if not self._set_session_state_unless_abandoned("transcribing"):
                return

            infer_audio_data = (
                resample_pcm16_mono(audio_data, capture_sample_rate, 16000)
                if len(audio_data) % 2 == 0
                else audio_data
            )
            if self._retain_audio and len(infer_audio_data) % 2 == 0:
                self._save_diagnostic_audio(
                    infer_audio_data,
                    self._diagnostic_audio_dir / DIAGNOSTIC_MODEL_INPUT_FILENAME,
                    16000,
                )

            if config.backend != "willow":
                with self._lock:
                    self._transcription_wait_s = (
                        LOCAL_WAIT_PER_AUDIO_SECOND * len(infer_audio_data) / 32000
                    )

            if streaming_session is not None:
                # The backend handshake ran concurrently with capture; make sure
                # it completed (and surface its error) before finalizing. For
                # Whisper this is instantaneous; for Willow it normally finished
                # while the user was still speaking.
                streaming_attempt = 0
                replay_captured_audio = False
                willow_finalize = config.backend == "willow"
                finalize_deadline = None
                speech = has_probable_speech(
                    infer_audio_data, 16000, vad_mode=config.vad_mode
                )
                if willow_finalize:
                    from local_ai_dictation.willow import replay_seconds

                    replay_s = replay_seconds(len(infer_audio_data))
                    with self._lock:
                        self._transcription_wait_s = WILLOW_REPLAYS_ALLOWED * replay_s
                    finalize_deadline = (
                        time.monotonic()
                        + WILLOW_FINALIZE_DEADLINE_S
                        + WILLOW_REPLAYS_ALLOWED * replay_s
                    )
                    self._set_operation_deadline(finalize_deadline)
                    self._arm_finalize_watchdog(streaming_session, finalize_deadline)
                try:
                    if speech and (live_session_lost or session_ended()):
                        # The live session has only part of the audio, so its
                        # text would be partial: transcribe it all in a new one.
                        recording.attempts += 1
                        streaming_session.cancel()
                        self._wait_for_streaming_session(streaming_session)
                        streaming_session = self._start_replay_session(
                            finalize_deadline
                        )
                        replay_captured_audio = True
                    while True:
                        if willow_finalize:
                            self._raise_if_finalize_expired(finalize_deadline)
                        try:
                            if speech:
                                recording.attempts += 1
                            streaming_session.wait_ready()
                            if replay_captured_audio:
                                streaming_session.send_audio(infer_audio_data)
                            if speech:
                                self._append_diagnostic("🤖 Generating...")
                                try:
                                    transcript_text = streaming_session.finish()
                                finally:
                                    for line in getattr(
                                        streaming_session, "result_log", ()
                                    ):
                                        self._append_diagnostic(
                                            f"Willow result: {line}"
                                        )
                                self._require_text(transcript_text)
                                metadata = {"backend": config.backend}
                                warning = getattr(streaming_session, "warning", None)
                                if warning is not None:
                                    metadata["warning"] = warning
                                streaming_session = None
                                transcription = TranscriptionResult(
                                    text=transcript_text,
                                    device=(
                                        "cloud"
                                        if config.backend == "willow"
                                        else getattr(self._model, "_device", None)
                                    ),
                                    metadata=metadata,
                                )
                            else:
                                streaming_session.cancel()
                                self._wait_for_streaming_session(streaming_session)
                                streaming_session = None
                                transcription = TranscriptionResult(
                                    text="",
                                    metadata={
                                        "backend": config.backend,
                                        "silence_filtered": True,
                                    },
                                )
                            break
                        except ModelError as exc:
                            if willow_finalize and self._finalize_expired(
                                finalize_deadline
                            ):
                                self._raise_finalize_failure(exc)
                            if (
                                not self._should_retry_streaming_error(
                                    config, exc, streaming_attempt
                                )
                                or finalize_deadline - time.monotonic()
                                < replay_s + WILLOW_REPLAY_MARGIN_S
                            ):
                                raise
                            streaming_attempt += 1
                            self._append_diagnostic(
                                f"{exc.message}; retrying transcription ({streaming_attempt}/{WILLOW_STREAMING_RETRY_LIMIT})"
                            )
                            streaming_session.cancel()
                            self._wait_for_streaming_session(streaming_session)
                            if not self._sleep_until_retry(
                                streaming_attempt, finalize_deadline
                            ):
                                self._raise_finalize_failure(exc)
                            streaming_session = self._start_replay_session(
                                finalize_deadline
                            )
                            replay_captured_audio = True
                            continue
                finally:
                    if willow_finalize:
                        self._set_operation_deadline(None)
            else:
                recording.attempts = 1
                transcription, temp_path, _infer_start, _infer_end = self._transcriber(
                    config,
                    self._model,
                    infer_audio_data,
                    16000,
                    status_stream=self._diagnostic_stream,
                )
                if transcription.metadata.get("silence_filtered"):
                    recording.attempts = 0
                else:
                    self._require_text(transcription.text)
            with self._lock:
                abandoned = self._session_abandoned
                self._session_delivering = not abandoned
            if abandoned:
                # During shutdown nobody reads it, and printing while the
                # interpreter exits can abort the process.
                if not self._shutdown_requested.is_set():
                    self._append_diagnostic(
                        "Dropped a transcript that finished after the stop timed out"
                    )
                return
            if self._copy_to_clipboard(transcription):
                self._dispatch_paste(transcription)
            metadata = transcription.metadata
            if metadata.get("truncated"):
                metadata["warning"] = "The text was cut off, so the end may be missing."
            if metadata.get("silence_filtered"):
                outcome, group = "silence_filtered", None
            elif "warning" in metadata:
                outcome = "incomplete_text"
            else:
                outcome, group = "text", DELIVERED
            self._close_recording(recording, outcome, group)
            # Clients show the warning with the text.
            if "warning" in metadata:
                metadata["warning"] = self._with_recording_notice(
                    metadata["warning"], recording
                )
            elif group is not None and not recording.saved:
                metadata["warning"] = recording.notice()
            self._complete_session(transcription)
        except Exception as exc:
            if isinstance(exc, NoTextError):
                outcome = exc.outcome
                # Noise is the usual cause of an explicit empty answer.
                if outcome == NoTextError.outcome:
                    group = BLANK
            self._append_diagnostic(f"Session error: {exc}")
            self._close_recording(recording, outcome, group)
            self._set_session_error_unless_abandoned(
                self._with_recording_notice(str(exc), recording),
                exc.code if isinstance(exc, ModelError) else None,
            )
        finally:
            if streaming_session is not None:
                streaming_session.cancel()
                self._wait_for_streaming_session(streaming_session)
            with self._lock:
                self._active_streaming_session = None
                self._transcription_wait_s = 0.0
            # Does nothing when the text or the error was reported above.
            self._close_recording(recording, outcome, group)
            if temp_path:
                try:
                    import os

                    os.unlink(temp_path)
                except Exception:
                    pass
            self._session_finished.set()

    @staticmethod
    def _wait_for_streaming_session(streaming_session: Any) -> None:
        wait_finished = getattr(streaming_session, "wait_finished", None)
        if callable(wait_finished):
            wait_finished()

    def _start_replay_session(self, finalize_deadline: float) -> Any:
        streaming_session = self._model.start_streaming()
        with self._lock:
            self._active_streaming_session = streaming_session
        self._arm_finalize_watchdog(streaming_session, finalize_deadline)
        return streaming_session

    def _set_operation_deadline(self, deadline: float | None) -> None:
        setter = getattr(self._model, "set_operation_deadline", None)
        if callable(setter):
            setter(deadline)

    def _arm_finalize_watchdog(self, streaming_session: Any, deadline: float) -> None:
        def fire() -> None:
            remaining = deadline - time.monotonic()
            if remaining > 0:
                time.sleep(remaining)
            cancel = getattr(streaming_session, "cancel", None)
            if callable(cancel):
                cancel()

        threading.Thread(target=fire, daemon=True).start()

    def _finalize_expired(self, deadline: float) -> bool:
        return self._shutdown_requested.is_set() or time.monotonic() >= deadline

    @staticmethod
    def _raise_finalize_failure(cause: ModelError | None) -> None:
        if isinstance(cause, NoTextError):
            raise cause
        raise ModelError(
            MODEL_TRANSCRIBE_FAILED,
            "Willow did not return the text in time. Record again, or switch the model.",
        ) from cause

    def _raise_if_finalize_expired(self, deadline: float) -> None:
        if self._finalize_expired(deadline):
            self._raise_finalize_failure(None)

    def _sleep_until_retry(self, attempt: int, deadline: float) -> bool:
        delay = WILLOW_STREAMING_RETRY_DELAYS_S[
            min(attempt - 1, len(WILLOW_STREAMING_RETRY_DELAYS_S) - 1)
        ]
        end = min(time.monotonic() + delay, deadline)
        while time.monotonic() < end:
            if self._shutdown_requested.is_set():
                return False
            time.sleep(min(0.05, end - time.monotonic()))
        return time.monotonic() < deadline

    @staticmethod
    def _should_retry_streaming_error(
        config: DictationConfig,
        error: ModelError,
        attempt: int,
    ) -> bool:
        if config.backend != "willow" or attempt >= WILLOW_STREAMING_RETRY_LIMIT:
            return False
        if error.code != MODEL_TRANSCRIBE_FAILED:
            return False
        if isinstance(error, NoTextError):
            return True
        message = error.message.lower()
        if any(marker in message for marker in _WILLOW_AUTH_REJECTION_MARKERS):
            return False
        return any(marker in message for marker in _WILLOW_RETRYABLE_MARKERS)

    @staticmethod
    def _save_diagnostic_audio(audio_data: bytes, path: Path, sample_rate: int) -> None:
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(path.parent, 0o700)
        save_audio(audio_data, str(path), sample_rate=sample_rate)
        os.chmod(path, 0o600)

    def shutdown(self) -> None:
        """Stop the bridge within a bounded time; the running session is abandoned.

        Its result is dropped unless its delivery to the clipboard had begun.

        Only out-of-process work is stopped: an engine's abort() ends its
        child (tstt's CLI), which the restart's SIGKILL would orphan. An
        in-process engine (Kestrel, transcribe.cpp) is left to process exit:
        its close() waits for a running inference and would free the engine
        under it.
        """
        with self._lock:
            # Before the stop events, so a worker that sees them is abandoned.
            self._session_abandoned = True
            streaming_session = self._active_streaming_session
            model = self._model
        self._shutdown_requested.set()
        self._stop_requested.set()
        if streaming_session is not None:
            streaming_session.cancel()
        abort = getattr(model, "abort", None)
        if callable(abort):
            try:
                abort()
            except Exception as exc:
                self._append_diagnostic(f"Model abort failed: {exc}")
        thread = self._session_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=SHUTDOWN_JOIN_S)
            # Does nothing when the worker closed it in time.
            self._close_recording(self._recording, "shutdown", UNRESOLVED)
        with self._lock:
            self._state = "stopped"
            self._started_at = None
        self._notify_status()

    def start_session(self) -> dict[str, Any]:
        with self._lock:
            if self._state in {"starting", "recording", "transcribing"}:
                raise BridgeStateError(f"Cannot start while session is {self._state}")
            if self._model_loading:
                raise BridgeStateError("Model is still loading or warming")
            if self._session_thread is not None and self._session_thread.is_alive():
                raise BridgeStateError(
                    "Cannot start while the previous session is still winding down"
                )
            self._stop_requested.clear()
            self._session_finished.clear()
            self._session_abandoned = False
            self._session_delivering = False
            self._state = "starting"
            self._started_at = time.time()
            self._recording_started_at = None
            self._clipboard_copied_at = None
            self._paste_dispatched_at = None
            self._last_error = None
            self._last_error_code = None
            self._error_unseen = False
            self._recording = Recording(self._recordings_dir, self._append_diagnostic)
            self._session_thread = threading.Thread(
                target=self._session_worker, daemon=True
            )
            self._session_thread.start()
            payload = self.get_session_payload()
        self._notify_status()
        return payload

    def stop_session(self) -> dict[str, Any]:
        with self._lock:
            if self._error_unseen:
                self._error_unseen = False
                return self.get_session_payload()
            if self._state not in {"starting", "recording"}:
                raise BridgeStateError(f"Cannot stop while session is {self._state}")
            self._stop_requested.set()
            if self._state == "starting" and not self._model_loaded:
                self._complete_cancelled_before_recording()
                return self.get_session_payload()
            opening = (
                self._active_streaming_session if self._state == "starting" else None
            )
        if opening is not None:
            opening.cancel()
        thread = self._session_thread
        if thread is not None:
            thread.join(timeout=min(self._transcript_timeout, SESSION_STOP_WAIT_S))
            with self._lock:
                transcription_wait = self._transcription_wait_s
            thread.join(timeout=transcription_wait)
        if not self._session_finished.is_set():
            with self._lock:
                streaming_session = self._active_streaming_session
            if streaming_session is not None:
                streaming_session.cancel()
            if thread is not None:
                thread.join(timeout=1.0)
        if not self._session_finished.is_set():
            recording = self._recording
            with self._lock:
                delivering = self._session_delivering
                if not delivering:
                    self._session_abandoned = True
            if not delivering:
                self._close_recording(recording, "stop_timeout", UNRESOLVED)
                message = self._with_recording_notice(
                    "Timed out waiting for session to stop", recording
                )
                with self._lock:
                    self._state = "error"
                    self._last_error = message
                    self._last_error_code = None
                self._notify_status()
                raise TimeoutError(message)
            # The text is already on its way to the clipboard; report that
            # instead of a failure.
            if thread is not None:
                thread.join(timeout=5.0)
        return self.get_session_payload()

    def toggle_session(self) -> dict[str, Any]:
        with self._lock:
            state = self._state
            error_unseen = self._error_unseen
        if state in {"starting", "recording"} or error_unseen:
            return self.stop_session()
        if state == "transcribing":
            raise BridgeStateError("Session is still transcribing")
        return self.start_session()

    def clear_history(self) -> dict[str, Any]:
        with self._lock:
            self._history.clear()
            self._last_transcript = None
            self._last_completed_at = None
            payload = self.get_session_payload()
        self._notify_status()
        return payload

    def _health_payload_locked(self) -> dict[str, Any]:
        return {
            "schema_version": BRIDGE_SCHEMA_VERSION,
            "ok": True,
            "bridge": {
                "backend": "local-ai-dictation-bridge",
                "model_backend": self.backend,
                "model_loaded": self._model_loaded,
                "model_loading": self._model_loading,
                "e2e_mode": self._e2e_mode,
            },
            "session": self.get_session_payload(),
        }

    def health_payload(self) -> dict[str, Any]:
        with self._lock:
            return self._health_payload_locked()

    def wait_for_status_update(
        self, after_version: int | None, *, timeout: float = 15.0
    ) -> tuple[int, dict[str, Any] | None]:
        with self._lock:
            if after_version is None:
                return self._event_version, self._health_payload_locked()
            updated = self._event_condition.wait_for(
                lambda: (
                    self._event_version != after_version
                    or self._shutdown_requested.is_set()
                ),
                timeout=timeout,
            )
            if not updated or self._shutdown_requested.is_set():
                return self._event_version, None
            return self._event_version, self._health_payload_locked()

    def get_session_payload(self) -> dict[str, Any]:
        with self._lock:
            return {
                "schema_version": BRIDGE_SCHEMA_VERSION,
                "state": self._state,
                "started_at": self._started_at,
                "recording_started_at": self._recording_started_at,
                "last_completed_at": self._last_completed_at,
                "clipboard_copied_at": self._clipboard_copied_at,
                "paste_dispatched_at": self._paste_dispatched_at,
                "last_transcript": self._last_transcript,
                "last_error": self._last_error,
                "last_error_code": self._last_error_code,
                "auth_required": self._last_error_code == WILLOW_AUTH_REQUIRED,
                "model_loaded": self._model_loaded,
                "model_loading": self._model_loading,
                "history": list(self._history),
                "config": {
                    "backend": self.backend,
                    "cpu": self.cpu,
                    "input_device": self.input_device,
                    "vad": self.vad,
                    "max_silence_ms": self.max_silence_ms,
                    "min_speech_ms": self.min_speech_ms,
                    "vad_mode": self.vad_mode,
                    "debug": self.debug,
                    "clipboard": self.clipboard,
                    "retain_audio": self._retain_audio,
                },
                "stderr_tail": list(self._stderr_tail[-20:]),
            }


class _BridgeHandler(BaseHTTPRequestHandler):
    controller: DictationBridgeController

    def do_GET(self) -> None:  # noqa: N802 - stdlib handler interface
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        if parsed.path == "/health":
            self._write_json(200, self.controller.health_payload())
            return
        if parsed.path == "/events":
            self._write_events()
            return
        if parsed.path == "/session":
            self._write_json(200, self.controller.get_session_payload())
            return
        if parsed.path == "/devices":
            devices = list_input_devices()
            self._write_json(
                200,
                {
                    "schema_version": 1,
                    "devices": [asdict(device) for device in devices],
                },
            )
            return
        if parsed.path == "/doctor":
            report = collect_doctor_report(
                check_model_cache=_truthy_query(query.get("check_model_cache")),
                backend=self.controller.backend,
            )
            self._write_json(200, asdict(report))
            return
        self._write_json(404, {"error": "not_found"})

    def do_POST(self) -> None:  # noqa: N802 - stdlib handler interface
        parsed = urlparse(self.path)
        try:
            if parsed.path == "/session/start":
                self._write_session_response(self.controller.start_session())
                return
            if parsed.path == "/session/stop":
                self._write_session_response(self.controller.stop_session())
                return
            if parsed.path == "/session/toggle":
                self._write_session_response(self.controller.toggle_session())
                return
            if parsed.path == "/session/clear-history":
                self._write_json(200, self.controller.clear_history())
                return
        except BridgeStateError as exc:
            self._write_json(409, {"error": "invalid_state", "detail": str(exc)})
            return
        except TimeoutError as exc:
            self._write_json(504, {"error": "timeout", "detail": str(exc)})
            return
        except Exception as exc:  # pragma: no cover - defensive transport layer
            self._write_json(500, {"error": "internal_error", "detail": str(exc)})
            return

        self._write_json(404, {"error": "not_found"})

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A003 - stdlib signature
        return

    def _write_json(self, status: int, payload: dict[str, Any]) -> None:
        encoded = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _write_session_response(self, payload: dict[str, Any]) -> None:
        status = 500 if payload.get("state") == "error" else 200
        self._write_json(status, payload)

    def _write_events(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "keep-alive")
        self.end_headers()

        version, payload = self.controller.wait_for_status_update(None)
        if payload is not None:
            self._write_sse("session", payload)

        while True:
            version, payload = self.controller.wait_for_status_update(
                version, timeout=15.0
            )
            if payload is None:
                try:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    return
                continue
            try:
                self._write_sse("session", payload)
            except (BrokenPipeError, ConnectionResetError):
                return

    def _write_sse(self, event: str, payload: dict[str, Any]) -> None:
        encoded = json.dumps(payload).encode("utf-8")
        self.wfile.write(f"event: {event}\n".encode("utf-8"))
        self.wfile.write(b"data: ")
        self.wfile.write(encoded)
        self.wfile.write(b"\n\n")
        self.wfile.flush()


def _truthy_query(values: list[str] | None) -> bool:
    if not values:
        return False
    return values[0].strip().lower() in {"1", "true", "yes", "on"}


def _env_truthy(name: str, env: Mapping[str, str]) -> bool:
    value = env.get(name)
    if value is None:
        return False
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, env: Mapping[str, str], default: int) -> int:
    value = env.get(name)
    if value is None or not value.strip():
        return default
    return int(value)


def _parse_input_device(value: Any) -> int | str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        return text


def make_bridge_server(
    host: str,
    port: int,
    *,
    controller: DictationBridgeController,
) -> ThreadingHTTPServer:
    handler = type(
        "LocalAIDictationBridgeHandler", (_BridgeHandler,), {"controller": controller}
    )
    return ThreadingHTTPServer((host, port), handler)


def build_bridge_controller_from_namespace(
    namespace: Any,
    *,
    env: Mapping[str, str] | None = None,
) -> DictationBridgeController:
    source_env = os.environ if env is None else env
    backend = getattr(namespace, "backend", None)
    return DictationBridgeController(
        backend=get_backend(source_env) if backend in {None, ""} else str(backend),
        cpu=bool(getattr(namespace, "cpu", False)),
        input_device=_parse_input_device(getattr(namespace, "input_device", None)),
        vad=bool(getattr(namespace, "vad", False)),
        max_silence_ms=int(getattr(namespace, "max_silence_ms", 1200)),
        min_speech_ms=int(getattr(namespace, "min_speech_ms", 300)),
        vad_mode=int(getattr(namespace, "vad_mode", 2)),
        debug=bool(getattr(namespace, "debug", False)),
        log_file=str(getattr(namespace, "log_file", "transcriber.debug.log")),
        clipboard=bool(getattr(namespace, "clipboard", True)),
        e2e_mode=_env_truthy("LOCAL_AI_DICTATION_E2E_MODE", source_env),
        e2e_transcript=source_env.get(
            "LOCAL_AI_DICTATION_E2E_TRANSCRIPT", DEFAULT_E2E_TRANSCRIPT
        ),
        e2e_start_delay_ms=_env_int(
            "LOCAL_AI_DICTATION_E2E_START_DELAY_MS", source_env, 0
        ),
        e2e_stop_delay_ms=_env_int(
            "LOCAL_AI_DICTATION_E2E_STOP_DELAY_MS", source_env, 0
        ),
        status_notifier=_build_status_notifier(source_env),
        paste_notifier=_build_hyprland_paste_notifier(source_env),
        retain_audio=_env_truthy("LOCAL_AI_DICTATION_RETAIN_AUDIO", source_env),
        diagnostic_audio_dir=(
            Path(
                source_env.get("XDG_STATE_HOME", str(Path.home() / ".local" / "state"))
            )
            / "local-ai-dictation"
            / "diagnostic-audio"
        ),
        recordings_directory=recordings_dir(source_env),
    )


def run_bridge_server(namespace: Any) -> int:
    host = str(getattr(namespace, "host", "127.0.0.1"))
    port = int(getattr(namespace, "port", 8765))
    controller = build_bridge_controller_from_namespace(namespace)
    controller.start_model_warmup()
    server = make_bridge_server(host, port, controller=controller)
    # E2E mode records nothing, so it leaves the live audio policy alone.
    keep_ready = (
        None
        if _env_truthy("LOCAL_AI_DICTATION_E2E_MODE", os.environ)
        else CaptureKeepReady.start()
    )

    shutdown_requested = threading.Event()
    previous_sigint = signal.getsignal(signal.SIGINT)
    previous_sigterm = signal.getsignal(signal.SIGTERM)

    def _request_shutdown(signum: int, frame: Any) -> None:
        shutdown_requested.set()
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _request_shutdown)
    signal.signal(signal.SIGTERM, _request_shutdown)

    print(
        f"AI Dictation bridge listening on http://{host}:{port} ({controller.backend})"
    )
    print("Run the Windows app, then use its button or hotkey to start/stop recording.")

    try:
        server.serve_forever(poll_interval=0.25)
    finally:
        signal.signal(signal.SIGINT, previous_sigint)
        signal.signal(signal.SIGTERM, previous_sigterm)
        if not shutdown_requested.is_set():
            server.shutdown()
        server.server_close()
        controller.shutdown()
        if keep_ready is not None:
            keep_ready.stop()
    return 0
