#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

BRIDGE_URL = os.environ.get("LOCAL_AI_DICTATION_BRIDGE_URL", "http://127.0.0.1:8765")
STATE_HOME = Path(
    os.environ.get("XDG_STATE_HOME", str(Path.home() / ".local" / "state"))
)
STATE_DIR = STATE_HOME / "local-ai-dictation-waybar"
STATE_DIR.mkdir(parents=True, exist_ok=True)
LAST_STATE_PATH = STATE_DIR / "last-state"
LAST_COMPLETED_PATH = STATE_DIR / "last-completed-at"
BACKEND_STATE_PATH = STATE_HOME / "local-ai-dictation" / "backend.json"
ASSET_DIR = Path(os.environ.get("LOCAL_AI_DICTATION_ASSET_DIR", "/nonexistent"))
# Matches BACKEND_LABELS in src/local_ai_dictation/backend_state.py; this script
# runs standalone from the Waybar config, outside the package environment.
BACKEND_LABELS = {
    "whisper": "Whisper",
    "parakeet": "Parakeet Ultra",
    "parakeet-redux": "Parakeet Redux",
    "bark": "Bark 3.0",
    "bark-pro": "Bark 3.0 Pro",
    "cohere": "Cohere 2",
    "cohere-nano": "Cohere 2 Nano",
    "tstt": "tstt",
    "willow": "Willow",
}
START_CUE = ASSET_DIR / "session-start.wav"
COMPLETE_CUE = ASSET_DIR / "session-complete.wav"


def preferred_backend() -> str:
    try:
        payload = json.loads(BACKEND_STATE_PATH.read_text(encoding="utf-8"))
        backend = str(payload.get("backend") or "whisper").strip().lower()
    except Exception:
        backend = "whisper"
    return backend if backend in BACKEND_LABELS else "whisper"


def backend_label(value: str) -> str:
    return BACKEND_LABELS.get(value, "Whisper")


def read_last_state() -> str | None:
    try:
        value = LAST_STATE_PATH.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return None
    return value or None


def write_last_state(state: str) -> None:
    LAST_STATE_PATH.write_text(state, encoding="utf-8")


def read_last_completed_at() -> str | None:
    try:
        value = LAST_COMPLETED_PATH.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return None
    return value or None


def write_last_completed_at(completed_at: str) -> None:
    LAST_COMPLETED_PATH.write_text(completed_at, encoding="utf-8")


def play_cue(path: Path) -> None:
    if not path.exists():
        return
    candidates = [
        [shutil.which("paplay"), str(path)],
        [shutil.which("pw-play"), str(path)],
        [shutil.which("ffplay"), "-v", "quiet", "-nodisp", "-autoexit", str(path)],
    ]
    for command in candidates:
        executable = command[0]
        if not executable:
            continue
        subprocess.Popen(
            [executable, *command[1:]],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return


def active_window_class() -> str:
    try:
        completed = subprocess.run(
            ["hyprctl", "-j", "activewindow"],
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0 or not completed.stdout.strip():
            return ""
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError:
        return ""
    if not isinstance(payload, dict):
        return ""
    return str(payload.get("class") or "")


def hyprland_uses_lua_config() -> bool:
    # Hyprland 0.56 fixes the config manager per compositor start. Only the Lua
    # manager (hyprland.lua) answers "ok" to eval; the legacy manager rejects it.
    completed = subprocess.run(
        ["hyprctl", "eval", "return 1"],
        capture_output=True,
        text=True,
        check=False,
    )
    return completed.stdout.strip() == "ok"


# Matches DEFAULT_PASTE_SHORTCUTS, parse_paste_shortcuts and _paste_shortcut in
# src/local_ai_dictation/bridge.py; change both together.
PASTE_SHORTCUTS_ENV = "LOCAL_AI_DICTATION_PASTE_SHORTCUTS"
PASTE_MODIFIERS = {"CTRL", "SHIFT", "ALT", "SUPER"}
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


def parse_paste_shortcuts(value: str) -> list[tuple[str, tuple[tuple[str, ...], str]]]:
    entries = []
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
            or any(mod not in PASTE_MODIFIERS for mod in mods)
        ):
            raise ValueError(
                f"Invalid paste shortcut {entry!r} in {PASTE_SHORTCUTS_ENV}: "
                "expected CLASS=MODS+KEY with MODS from CTRL, SHIFT, ALT, SUPER"
            )
        entries.append((pattern.strip().casefold(), (mods, key)))
    return entries


def paste_shortcut(window_class: str) -> tuple[tuple[str, ...], str]:
    # User entries come first, so they override the defaults.
    entries = [
        *parse_paste_shortcuts(os.environ.get(PASTE_SHORTCUTS_ENV, "")),
        *parse_paste_shortcuts(DEFAULT_PASTE_SHORTCUTS),
    ]
    folded = window_class.casefold()
    for pattern, shortcut in entries:
        if pattern.endswith("*"):
            if folded.startswith(pattern[:-1]):
                return shortcut
        elif folded == pattern:
            return shortcut
    return ("CTRL",), "V"


def send_paste_shortcut() -> None:
    mods, key = paste_shortcut(active_window_class())
    if hyprland_uses_lua_config():
        # The Lua manager evaluates dispatch arguments as a Lua dispatcher and
        # rejects legacy dispatcher syntax.
        lua_mods = " + ".join(mods)
        dispatch = [
            f'hl.dsp.send_shortcut({{ mods = "{lua_mods}", key = "{key}", window = "activewindow" }})'
        ]
    else:
        legacy_mods = " ".join(mods)
        dispatch = ["sendshortcut", f"{legacy_mods},{key},activewindow"]
    subprocess.run(
        ["hyprctl", "dispatch", *dispatch],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )


def classify(payload: dict[str, object] | None) -> tuple[str, str, str, str]:
    preferred = preferred_backend()
    preferred_text = backend_label(preferred)
    module_text = f"󰍬 {preferred_text}"
    if not payload:
        return (
            "offline",
            module_text,
            f"{preferred_text} offline",
            f"Bridge offline\nPreferred model: {preferred_text}",
        )

    bridge = payload.get("bridge")
    session = payload.get("session")
    if not isinstance(bridge, dict) or not isinstance(session, dict):
        return ("error", module_text, "AI Dictation error", "Unexpected bridge payload")

    running_backend = str(
        (session.get("config") or {}).get("backend")
        if isinstance(session.get("config"), dict)
        else preferred
    )
    running_backend = (
        running_backend if running_backend in BACKEND_LABELS else preferred
    )
    running_text = backend_label(running_backend)
    module_text = f"󰍬 {running_text}"
    state = str(session.get("state") or "idle")
    model_loaded = bool(bridge.get("model_loaded"))
    last_error = session.get("last_error")
    transcript = None
    cut_off = False
    fallback_device = None
    last_transcript = session.get("last_transcript")
    if isinstance(last_transcript, dict):
        transcript = str(last_transcript.get("transcript") or "").strip() or None
        metadata = last_transcript.get("metadata")
        if isinstance(metadata, dict):
            cut_off = bool(metadata.get("truncated"))
            # Set by Cohere when the NVIDIA GPU was too full to load it.
            if metadata.get("device_fallback") == "nvidia-out-of-memory":
                fallback_device = (
                    "Radeon" if last_transcript.get("device") == "igpu" else "CPU"
                )

    if state == "recording":
        return (
            state,
            module_text,
            f"{running_text} recording",
            f"Recording with {running_text}…\nLeft click to stop\nRight click to switch model",
        )
    if state == "starting" or bool(session.get("model_loading")):
        message = (
            "Loading model and preparing to record…"
            if not model_loaded
            else "Preparing to record…"
        )
        return (
            "starting",
            module_text,
            f"{running_text} starting",
            f"{message}\nLeft click: start/stop\nRight click: switch model",
        )
    if state == "transcribing":
        return (
            state,
            module_text,
            f"{running_text} transcribing",
            f"Transcribing with {running_text}…",
        )
    if state == "error":
        return (
            state,
            module_text,
            f"{running_text} error",
            str(last_error or "Bridge error"),
        )
    if model_loaded:
        tooltip = f"{running_text} ready\nLeft click: record\nRight click: switch model"
        if transcript:
            warning = (
                "Warning: the text was cut off, so the end may be missing.\n"
                if cut_off
                else ""
            )
            if fallback_device is not None:
                warning += (
                    f"Ran on the {fallback_device}: the NVIDIA card did not have "
                    "enough free memory.\n"
                )
            tooltip = f"{running_text} ready\n{warning}Last transcript:\n{transcript}"
        return ("idle", module_text, f"{running_text} ready", tooltip)
    if preferred == "willow":
        return (
            "idle",
            module_text,
            f"{preferred_text} ready",
            "Ready. First recording will connect to Willow Voice cloud.\nLeft click: record\nRight click: switch model",
        )
    return (
        "idle",
        module_text,
        f"{preferred_text} ready",
        f"Ready. First recording will load {preferred_text}.\nLeft click: record\nRight click: switch model",
    )


try:
    with urlopen(f"{BRIDGE_URL}/health", timeout=1.0) as response:
        payload = json.loads(response.read().decode("utf-8"))
except (URLError, TimeoutError, OSError, json.JSONDecodeError):
    payload = None

state, icon, text, tooltip = classify(payload)
previous_state = read_last_state()
previous_completed_at = read_last_completed_at()
completed_at = None
paste_dispatched_at = None
transcript_text = ""
if isinstance(payload, dict):
    session = payload.get("session")
    if isinstance(session, dict):
        raw_completed_at = session.get("last_completed_at")
        if raw_completed_at is not None:
            completed_at = str(raw_completed_at)
        paste_dispatched_at = session.get("paste_dispatched_at")
        last_transcript = session.get("last_transcript")
        if isinstance(last_transcript, dict):
            transcript_text = str(last_transcript.get("transcript") or "").strip()

if previous_state != state:
    if state in {"starting", "recording"} and previous_state not in {
        "starting",
        "recording",
    }:
        play_cue(START_CUE)
    elif state == "idle" and previous_state in {
        "starting",
        "recording",
        "transcribing",
    }:
        play_cue(COMPLETE_CUE)
    write_last_state(state)

if completed_at is not None and completed_at != previous_completed_at:
    write_last_completed_at(completed_at)
    if (
        previous_completed_at is not None
        and transcript_text
        and paste_dispatched_at is None
    ):
        send_paste_shortcut()

print(json.dumps({"text": icon, "alt": text, "tooltip": tooltip, "class": state}))
