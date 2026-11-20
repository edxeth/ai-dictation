from __future__ import annotations

import threading
from pathlib import Path

from local_ai_dictation import capture_keep_ready
from local_ai_dictation.capture_keep_ready import CaptureKeepReady


class _FakeClient:
    """A keep-ready client that runs until released or stopped."""

    def __init__(self, command, **kwargs):
        self.command = command
        self.kwargs = kwargs
        self.done = threading.Event()
        self.status = 0

    def wait(self, timeout=None):
        self.done.wait(timeout)
        return self.status

    def poll(self):
        return self.status if self.done.is_set() else None

    def terminate(self):
        self.done.set()

    def kill(self):
        self.done.set()


class _ClientFactory:
    def __init__(self):
        self.clients: list[_FakeClient] = []
        self.started = threading.Semaphore(0)

    def __call__(self, command, **kwargs):
        client = _FakeClient(command, **kwargs)
        self.clients.append(client)
        self.started.release()
        return client


def _which(name: str) -> str:
    return f"/usr/bin/{name}"


# Requirement: while the bridge runs, a PipeWire client asks WirePlumber to keep
# slow-resume microphones idle instead of suspended (session.fast-capture-start,
# WirePlumber 0.5.19), and the kernel stops that client when the bridge dies.
def test_keep_ready_client_requests_fast_capture_start(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(capture_keep_ready.shutil, "which", _which)
    factory = _ClientFactory()

    keeper = CaptureKeepReady.start({"XDG_RUNTIME_DIR": str(tmp_path)}, popen=factory)
    assert keeper is not None
    assert factory.started.acquire(timeout=2)
    keeper.stop()

    client = factory.clients[0]
    assert client.command[:4] == ["/usr/bin/setpriv", "--pdeathsig", "TERM", "--"]
    assert client.command[4] == "/usr/bin/pw-mon"
    config_path = Path(client.kwargs["env"]["PIPEWIRE_CONFIG_NAME"])
    assert config_path.is_relative_to(tmp_path)
    assert "session.fast-capture-start = true" in config_path.read_text(
        encoding="utf-8"
    )
    assert client.done.is_set()


# Requirement: the request survives a PipeWire restart; pw-mon exits when the
# daemon goes away, so the bridge starts a new client.
def test_keep_ready_client_is_restarted_after_it_exits(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(capture_keep_ready.shutil, "which", _which)
    monkeypatch.setattr(capture_keep_ready, "RESTART_DELAYS_S", (0.0,))
    factory = _ClientFactory()

    keeper = CaptureKeepReady.start({"XDG_RUNTIME_DIR": str(tmp_path)}, popen=factory)
    assert keeper is not None
    assert factory.started.acquire(timeout=2)
    factory.clients[0].done.set()  # PipeWire stopped
    assert factory.started.acquire(timeout=2)
    keeper.stop()

    assert len(factory.clients) == 2


# Requirement: the keep-ready client is optional; when it cannot be set up the
# bridge still starts.
def test_keep_ready_setup_failure_does_not_raise(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(capture_keep_ready.shutil, "which", _which)
    blocked = tmp_path / "local-ai-dictation"
    blocked.write_text("not a directory", encoding="utf-8")

    assert CaptureKeepReady.start({"XDG_RUNTIME_DIR": str(tmp_path)}) is None


def test_keep_ready_client_is_skipped_without_pw_mon(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(capture_keep_ready.shutil, "which", lambda name: None)

    assert CaptureKeepReady.start({"XDG_RUNTIME_DIR": str(tmp_path)}) is None


# Requirement: no keep-ready client can outlive a crashed bridge; without
# setpriv (parent-death signal) the client is not started.
def test_keep_ready_client_is_skipped_without_setpriv(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(
        capture_keep_ready.shutil,
        "which",
        lambda name: None if name == "setpriv" else f"/usr/bin/{name}",
    )

    assert CaptureKeepReady.start({"XDG_RUNTIME_DIR": str(tmp_path)}) is None
