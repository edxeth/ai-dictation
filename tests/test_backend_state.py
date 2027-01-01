from __future__ import annotations

import json
from pathlib import Path

import pytest

import local_ai_dictation.cli as cli
from local_ai_dictation.backend_state import (
    BACKEND_LABELS,
    BACKEND_ORDER,
    KESTREL_BACKENDS,
    get_backend,
    set_backend,
    state_path,
    toggle_backend,
)
from local_ai_dictation.cli import main
from local_ai_dictation.desktop import bridge_start_command


def test_backend_state_defaults_to_cohere_nano_when_missing(
    tmp_path: Path, monkeypatch
):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("XDG_STATE_HOME", raising=False)

    assert get_backend() == "cohere-nano"


def test_backend_state_set_and_toggle_round_trip(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))

    assert set_backend("parakeet") == "parakeet"
    assert get_backend() == "parakeet"
    payload = json.loads(state_path().read_text(encoding="utf-8"))
    assert payload == {"backend": "parakeet"}

    # The cycle visits every backend once, local models before the cloud one.
    for expected in (
        "parakeet-redux",
        "bark",
        "bark-pro",
        "cohere",
        "cohere-nano",
        "tstt",
        "willow",
    ):
        assert toggle_backend() == expected
        assert get_backend() == expected
    assert toggle_backend() == "parakeet"


def test_every_backend_has_a_user_facing_label():
    assert BACKEND_LABELS == {
        "parakeet": "Parakeet Ultra",
        "parakeet-redux": "Parakeet Redux",
        "bark": "Bark 3.0",
        "bark-pro": "Bark 3.0 Pro",
        "cohere": "Cohere 2",
        "cohere-nano": "Cohere 2 Nano",
        "tstt": "tstt",
        "willow": "Willow",
    }
    assert tuple(BACKEND_LABELS) == BACKEND_ORDER
    assert KESTREL_BACKENDS == {"parakeet", "parakeet-redux", "bark", "bark-pro"}


def test_backend_cli_toggle_and_get_json(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))

    # Without a saved backend the cycle goes on from the default, Cohere 2 Nano.
    assert main(["backend", "toggle", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["backend"] == "tstt"
    assert payload["state_path"].endswith("backend.json")

    assert main(["backend", "get"]) == 0
    assert capsys.readouterr().out.strip() == "tstt"


@pytest.mark.parametrize(
    "backend",
    [
        "willow",
        "parakeet",
        "parakeet-redux",
        "bark",
        "bark-pro",
        "cohere",
        "cohere-nano",
        "tstt",
    ],
)
def test_backend_cli_sets_each_backend(tmp_path: Path, monkeypatch, capsys, backend):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))

    assert main(["backend", "set", backend]) == 0
    assert capsys.readouterr().out.strip() == backend
    assert get_backend() == backend


def test_backend_cli_rejects_an_unknown_backend(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))

    with pytest.raises(SystemExit):
        main(["backend", "set", "bark-ultra"])
    assert get_backend() == "cohere-nano"


def test_find_bridge_pids_matches_backend_argument_before_endpoint(monkeypatch):
    commands = {
        "local-ai-dictation bridge .*--host 127.0.0.1 --port 40125": "",
        "-m local_ai_dictation.cli bridge .*--host 127.0.0.1 --port 40125": "4321\n",
    }

    class _Completed:
        returncode = 0

        def __init__(self, stdout: str):
            self.stdout = stdout

    def _fake_run(command, **kwargs):
        assert command[:3] == ["pgrep", "-f", "--"]
        return _Completed(commands[command[3]])

    monkeypatch.setattr(cli.subprocess, "run", _fake_run)
    monkeypatch.setattr(cli.os, "getpid", lambda: 9999)

    assert cli._find_bridge_pids("127.0.0.1", 40125) == [4321]


def test_restart_bridge_uses_requested_custom_endpoint(monkeypatch, tmp_path: Path):
    launcher = tmp_path / "home" / ".local" / "bin" / "local-ai-dictation-bridge"
    launcher.parent.mkdir(parents=True)
    launcher.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    monkeypatch.setattr(cli, "_find_bridge_pids", lambda host, port: [])
    monkeypatch.setattr(cli, "_wait_for_bridge_ready", lambda host, port: True)

    popen_calls: list[list[str]] = []
    monkeypatch.setattr(
        cli.subprocess, "Popen", lambda command, **kwargs: popen_calls.append(command)
    )

    cli._restart_local_bridge("127.0.0.1", 40125)

    assert popen_calls == [
        [
            cli.sys.executable,
            "-m",
            "local_ai_dictation.cli",
            "bridge",
            "--host",
            "127.0.0.1",
            "--port",
            "40125",
        ]
    ]


def test_bridge_start_command_uses_persisted_backend_when_not_overridden(
    tmp_path: Path, monkeypatch
):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    set_backend("bark")

    assert (
        bridge_start_command("127.0.0.1", 8765)
        == "local-ai-dictation bridge --host 127.0.0.1 --port 8765 --backend bark"
    )
