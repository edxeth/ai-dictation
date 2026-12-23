from __future__ import annotations

import hashlib
import http.server
import json
import os
import platform
import stat
import sys
import threading
import time
import wave
from pathlib import Path

import pytest

from local_ai_dictation import model as model_module
from local_ai_dictation import tstt as tstt_module
from local_ai_dictation.errors import (
    MODEL_IMPORT_FAILED,
    MODEL_TRANSCRIBE_FAILED,
    ModelError,
)

TRANSCRIPT = "Run the focused tests."

# Mirrors the tstt v0.2.0 CLI (cli/main.c, src/wav.c): `-m model [-t n] file.wav ...`,
# one transcript line per file on stdout, diagnostics on stderr, exit status 1
# when the model or a file cannot be read. Its WAV reader takes 16 kHz PCM16,
# mono or stereo, and does not resample. Each call is logged for the test.
FAKE_CLI = """#!{python}
import json, os, sys, wave
args = sys.argv[1:]
model = args[args.index("-m") + 1]
threads = args[args.index("-t") + 1]
files = [a for i, a in enumerate(args) if not a.startswith("-") and args[i - 1] not in ("-m", "-t")]
if not os.path.isfile(model):
    print(model + ": No such file or directory", file=sys.stderr)
    sys.exit(1)
status = 0
for path in files:
    try:
        with wave.open(path, "rb") as w:
            fmt = (w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes())
    except (OSError, wave.Error):
        print("cannot read " + path, file=sys.stderr)
        status = 1
        continue
    with open(os.environ["FAKE_TSTT_LOG"], "a") as log:
        log.write(json.dumps({{"argv": sys.argv[1:], "path": path, "rate": fmt[0], "channels": fmt[1], "width": fmt[2], "frames": fmt[3]}}) + "\\n")
    if fmt[0] != 16000 or fmt[2] != 2 or fmt[1] not in (1, 2):
        print(path + ": need 16 kHz mono/stereo PCM16 or float32", file=sys.stderr)
        print("cannot read " + path, file=sys.stderr)
        status = 1
        continue
    print({transcript!r})
print("[tstt] load 0.7 ms", file=sys.stderr)
sys.exit(status)
"""


def _write_wav(path: Path, frames: bytes, *, rate: int, channels: int) -> Path:
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(2)
        wav_file.setframerate(rate)
        wav_file.writeframes(frames)
    return path


@pytest.fixture
def cache_home(monkeypatch, tmp_path) -> Path:
    home = tmp_path / "cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(home))
    return home


def _release_dir(cache_home: Path) -> Path:
    return cache_home / "local-ai-dictation" / "tstt" / "v0.2.0"


@pytest.fixture
def cli_log(monkeypatch, tmp_path) -> Path:
    log = tmp_path / "cli-calls.jsonl"
    monkeypatch.setenv("FAKE_TSTT_LOG", str(log))
    return log


def _calls(log: Path) -> list[dict]:
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text().splitlines()]


def _pin_release(monkeypatch, release: Path) -> None:
    """Pin the SHA256 sums to the files now in the release folder."""
    monkeypatch.setattr(
        tstt_module,
        "RELEASE_SHA256",
        {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in release.iterdir()
        },
    )


@pytest.fixture
def installed_release(monkeypatch, cache_home) -> Path:
    """A verified release in the app cache, with the fake CLI as its binary."""
    release = _release_dir(cache_home)
    release.mkdir(parents=True)
    binary = release / "tstt-linux-x86_64"
    binary.write_text(
        FAKE_CLI.format(python=sys.executable, transcript=TRANSCRIPT), encoding="utf-8"
    )
    binary.chmod(0o755)
    (release / "accurate.q8.tstt").write_bytes(b"model")
    (release / "MODELS-LICENSE.txt").write_text("CC-BY-4.0", encoding="utf-8")
    _pin_release(monkeypatch, release)
    return release


class _ReleaseServer:
    """Serves release assets over HTTP like the GitHub download URL."""

    def __init__(self, assets: dict[str, bytes]) -> None:
        self.assets = assets
        self.requests: list[str] = []
        server = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802 - http.server's hook name
                name = self.path.rsplit("/", 1)[-1]
                server.requests.append(self.path)
                body = server.assets.get(name)
                if body is None:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_args):
                pass

        self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._httpd.server_port}/v0.2.0"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


@pytest.fixture
def release_server(monkeypatch):
    assets = {
        "tstt-linux-x86_64": FAKE_CLI.format(
            python=sys.executable, transcript=TRANSCRIPT
        ).encode(),
        "accurate.q8.tstt": b"model weights",
        "MODELS-LICENSE.txt": b"CC-BY-4.0",
    }
    server = _ReleaseServer(assets)
    monkeypatch.setattr(tstt_module, "RELEASE_URL", server.url)
    monkeypatch.setattr(
        tstt_module,
        "RELEASE_SHA256",
        {name: hashlib.sha256(body).hexdigest() for name, body in assets.items()},
    )
    yield server
    server.close()


# Requirement: the release binary and model are downloaded once into the app
# cache, checked against SHA256 sums pinned in code, and the binary is runnable.
def test_first_load_downloads_the_pinned_release_into_the_app_cache_once(
    cache_home, release_server, cli_log, tmp_path
):
    engine = tstt_module.load_engine()

    release = _release_dir(cache_home)
    assert sorted(path.name for path in release.iterdir()) == [
        "MODELS-LICENSE.txt",
        "accurate.q8.tstt",
        "tstt-linux-x86_64",
    ]
    assert (release / "tstt-linux-x86_64").stat().st_mode & stat.S_IXUSR
    assert sorted(release_server.requests) == [
        "/v0.2.0/MODELS-LICENSE.txt",
        "/v0.2.0/accurate.q8.tstt",
        "/v0.2.0/tstt-linux-x86_64",
    ]
    wav = _write_wav(tmp_path / "a.wav", b"\0\0" * 1600, rate=16000, channels=1)
    assert engine.transcribe([str(wav)])[0].text == TRANSCRIPT

    tstt_module.load_engine()

    assert len(release_server.requests) == 3


# Requirement: a download whose SHA256 does not match the pin is rejected and
# never left in the cache, where a later load would trust it.
def test_download_with_a_wrong_checksum_fails_and_leaves_nothing_behind(
    cache_home, release_server
):
    release_server.assets["accurate.q8.tstt"] = b"tampered weights"

    with pytest.raises(ModelError, match="accurate.q8.tstt.*SHA256") as error:
        tstt_module.load_engine()

    assert error.value.code == MODEL_IMPORT_FAILED
    release = _release_dir(cache_home)
    assert "accurate.q8.tstt" not in [path.name for path in release.iterdir()]
    assert not [path for path in release.iterdir() if path.name.startswith(".")]


# Requirement (review F1): a cached release file that no longer matches its
# pinned SHA256 is never trusted or run; the error names the file, both digests
# and the cache folder to delete.
@pytest.mark.parametrize(
    "name", ["tstt-linux-x86_64", "accurate.q8.tstt", "MODELS-LICENSE.txt"]
)
def test_load_rejects_a_cached_file_that_does_not_match_its_pin(
    monkeypatch, installed_release, release_server, cli_log, tmp_path, name
):
    _pin_release(monkeypatch, installed_release)
    expected = tstt_module.RELEASE_SHA256[name]
    cached = installed_release / name
    if name == "tstt-linux-x86_64":
        cached.write_text('#!/bin/sh\necho unverified > "$FAKE_TSTT_LOG"\n')
    else:
        cached.write_bytes(b"modified on disk")
    actual = hashlib.sha256(cached.read_bytes()).hexdigest()

    with pytest.raises(ModelError) as error:
        engine = tstt_module.load_engine()
        wav = _write_wav(tmp_path / "a.wav", b"\0\0" * 1600, rate=16000, channels=1)
        engine.transcribe([str(wav)])

    assert error.value.code == MODEL_IMPORT_FAILED
    message = str(error.value)
    assert str(cached) in message
    assert expected in message and actual in message
    assert f"delete {installed_release}" in message.lower()
    assert not cli_log.exists()
    assert release_server.requests == []


def _start_transcribe(engine, wav: Path) -> tuple[threading.Thread, list]:
    outcome: list = []

    def run() -> None:
        try:
            outcome.append(engine.transcribe([str(wav)]))
        except Exception as exc:  # noqa: BLE001 - the test inspects it
            outcome.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, outcome


def _wait_for_pid(marker: Path) -> int:
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if marker.exists() and marker.read_text().strip():
            return int(marker.read_text())
        time.sleep(0.02)
    raise AssertionError("the fake tstt CLI did not start")


def _process_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


# Requirement (review F5): close() from another thread (bridge shutdown) stops
# the running CLI, terminating it, or killing it when it ignores SIGTERM, and the
# waiting transcription fails instead of returning text.
@pytest.mark.parametrize("trap", ["", "trap '' TERM\n"], ids=["term", "ignores-term"])
def test_close_from_another_thread_stops_the_running_cli(
    monkeypatch, installed_release, tmp_path, trap
):
    marker = tmp_path / "cli.pid"
    monkeypatch.setenv("FAKE_TSTT_PID", str(marker))
    (installed_release / "tstt-linux-x86_64").write_text(
        f'#!/bin/sh\n{trap}echo $$ > "$FAKE_TSTT_PID"\nexec sleep 30\n',
        encoding="utf-8",
    )
    _pin_release(monkeypatch, installed_release)
    monkeypatch.setattr(tstt_module, "_CLOSE_GRACE_S", 0.3)
    engine = tstt_module.load_engine()
    wav = _write_wav(tmp_path / "speech.wav", b"\0\0" * 1600, rate=16000, channels=1)
    thread, outcome = _start_transcribe(engine, wav)
    pid = _wait_for_pid(marker)

    started = time.monotonic()
    engine.close()
    thread.join(timeout=5)

    assert not thread.is_alive()
    assert time.monotonic() - started < 3
    assert not _process_exists(pid)
    (error,) = outcome
    assert isinstance(error, RuntimeError)
    assert "closed" in str(error) and "speech.wav" in str(error)


# Contract: a closed engine starts no new CLI run.
def test_closed_engine_refuses_to_transcribe(installed_release, cli_log, tmp_path):
    engine = tstt_module.load_engine()
    wav = _write_wav(tmp_path / "a.wav", b"\0\0" * 1600, rate=16000, channels=1)
    engine.close()

    with pytest.raises(RuntimeError, match="closed"):
        engine.transcribe([str(wav)])

    assert _calls(cli_log) == []


# Requirement: the release binary exists for Linux x86-64 only.
def test_load_fails_clearly_on_a_machine_the_release_binary_does_not_support(
    monkeypatch, cache_home, release_server
):
    monkeypatch.setattr(platform, "machine", lambda: "aarch64")

    with pytest.raises(ModelError, match="aarch64") as error:
        tstt_module.load_engine()

    assert error.value.code == MODEL_IMPORT_FAILED
    assert release_server.requests == []


# Requirement: one CLI run per utterance with `-m <model> -t 8 <wav>`; the
# transcript is its stdout, and the engine reports the CPU as its device.
def test_transcribe_runs_the_cli_with_the_model_on_eight_threads_per_wav(
    monkeypatch, installed_release, cli_log, tmp_path
):
    monkeypatch.setattr(os, "cpu_count", lambda: 16)
    engine = tstt_module.load_engine()
    first = _write_wav(tmp_path / "first.wav", b"\0\0" * 1600, rate=16000, channels=1)
    second = _write_wav(tmp_path / "second.wav", b"\0\0" * 3200, rate=16000, channels=1)

    results = engine.transcribe([str(first), str(second)])

    assert [(r.text, r.device) for r in results] == [
        (TRANSCRIPT, "cpu"),
        (TRANSCRIPT, "cpu"),
    ]
    model = str(installed_release / "accurate.q8.tstt")
    assert [call["argv"] for call in _calls(cli_log)] == [
        ["-m", model, "-t", "8", str(first)],
        ["-m", model, "-t", "8", str(second)],
    ]


# Boundary: more threads than the CPU has would oversubscribe it.
def test_thread_count_is_capped_at_the_cpu_count(
    monkeypatch, installed_release, cli_log, tmp_path
):
    monkeypatch.setattr(os, "cpu_count", lambda: 4)
    engine = tstt_module.load_engine()
    wav = _write_wav(tmp_path / "a.wav", b"\0\0" * 1600, rate=16000, channels=1)

    engine.transcribe([str(wav)])

    assert _calls(cli_log)[0]["argv"][2:4] == ["-t", "4"]


# Requirement: the CLI reads only 16 kHz WAV, so other capture formats are
# converted to 16 kHz mono PCM16 first, and the temporary file is removed.
def test_transcribe_converts_48k_stereo_capture_to_16k_mono(
    installed_release, cli_log, tmp_path
):
    engine = tstt_module.load_engine()
    capture = _write_wav(
        tmp_path / "capture.wav", b"\0\x40" * 2 * 48000, rate=48000, channels=2
    )

    (result,) = engine.transcribe([str(capture)])

    assert result.text == TRANSCRIPT
    (call,) = _calls(cli_log)
    assert (call["rate"], call["channels"], call["width"]) == (16000, 1, 2)
    assert abs(call["frames"] - 16000) <= 1
    assert call["path"] != str(capture)
    assert not Path(call["path"]).exists()


# Requirement: a relative path starting with "-" must reach the CLI as a file,
# not be parsed as one of its options.
def test_relative_paths_are_passed_as_absolute_paths(
    monkeypatch, installed_release, cli_log, tmp_path
):
    engine = tstt_module.load_engine()
    _write_wav(tmp_path / "-l", b"\0\0" * 1600, rate=16000, channels=1)
    monkeypatch.chdir(tmp_path)

    engine.transcribe(["-l"])

    assert _calls(cli_log)[0]["argv"][-1] == str(tmp_path / "-l")


# Contract: a CLI failure surfaces through transcribe_wav as
# MODEL_TRANSCRIBE_FAILED, naming the file and carrying the CLI's stderr.
def test_cli_failure_raises_a_transcribe_error_with_its_stderr(
    installed_release, cli_log, tmp_path
):
    engine = tstt_module.load_engine()
    wav = _write_wav(tmp_path / "speech.wav", b"\0\0" * 1600, rate=16000, channels=1)
    (installed_release / "accurate.q8.tstt").unlink()

    with pytest.raises(
        ModelError, match="status 1 on .*speech.wav.*accurate.q8.tstt: No such file"
    ) as error:
        model_module.transcribe_wav(engine, wav)

    assert error.value.code == MODEL_TRANSCRIBE_FAILED


# Requirement: a hung CLI is stopped after the run timeout, and the error names
# the file, instead of blocking the utterance forever.
def test_hung_cli_is_stopped_with_a_transcribe_error_naming_the_file(
    monkeypatch, installed_release, tmp_path
):
    binary = installed_release / "tstt-linux-x86_64"
    binary.write_text("#!/bin/sh\nexec sleep 30\n", encoding="utf-8")
    _pin_release(monkeypatch, installed_release)
    monkeypatch.setattr(tstt_module, "RUN_TIMEOUT_S", 0.5)
    engine = tstt_module.load_engine()
    wav = _write_wav(tmp_path / "speech.wav", b"\0\0" * 1600, rate=16000, channels=1)

    with pytest.raises(ModelError, match="speech.wav within 0.6 s") as error:
        model_module.transcribe_wav(engine, wav)

    assert error.value.code == MODEL_TRANSCRIBE_FAILED


# Requirement: recordings have no length limit, so a long one gives the CLI
# more time than a short one.
def test_cli_gets_more_time_for_a_long_recording(
    monkeypatch, installed_release, tmp_path
):
    binary = installed_release / "tstt-linux-x86_64"
    binary.write_text("#!/bin/sh\nsleep 1\necho the whole text\n", encoding="utf-8")
    _pin_release(monkeypatch, installed_release)
    monkeypatch.setattr(tstt_module, "RUN_TIMEOUT_S", 0.1)
    engine = tstt_module.load_engine()
    wav = _write_wav(
        tmp_path / "speech.wav", b"\0\0" * 16000 * 10, rate=16000, channels=1
    )

    assert model_module.transcribe_wav(engine, wav).text == "the whole text"


# Contract: an unreadable WAV fails with an error that names the file.
def test_unreadable_wav_raises_a_transcribe_error_naming_the_file(
    installed_release, cli_log, tmp_path
):
    engine = tstt_module.load_engine()
    broken = tmp_path / "broken.wav"
    broken.write_bytes(b"RIFF....WAVEjunk")

    with pytest.raises(ModelError, match="broken.wav") as error:
        model_module.transcribe_wav(engine, broken)

    assert error.value.code == MODEL_TRANSCRIBE_FAILED
    assert _calls(cli_log) == []


# Contract: diagnostics report the cache without downloading anything.
def test_check_model_cache_reports_presence_without_downloading(
    cache_home, release_server, installed_release
):
    report = tstt_module.check_model_cache()

    assert report["cache_present"] is True
    assert report["cache_path"] == str(installed_release)
    (installed_release / "accurate.q8.tstt").unlink()
    assert tstt_module.check_model_cache()["cache_present"] is False
    assert release_server.requests == []
