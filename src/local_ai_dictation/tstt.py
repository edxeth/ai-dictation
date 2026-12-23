"""tstt Accurate: NVIDIA parakeet-tdt_ctc-110m (int8) on the CPU, English only.

The engine runs the static tstt release CLI once per utterance. It never
touches a GPU. Users install the app with uv and may have no C compiler, so the
app downloads the pinned release binary and model once into its cache instead
of building tstt's C library. On a Ryzen 7 5800H with 8 threads and a busy
machine, an engine call took 58 ms median and 95 ms p95 on short clips (1.6
to 9.9 s), against 42 ms and 75 ms for the same model called in-process through
ctypes in the same session: the process start costs about 15 ms. Eight threads
were faster than sixteen in the benchmark on branch prototype/cohere-tstt-bench.

The tstt engine is MIT licensed; the model is CC-BY-4.0 by NVIDIA. Its license
file is kept next to the model in the cache.
"""

from __future__ import annotations

import hashlib
import os
import platform
import subprocess
import tempfile
import threading
import wave
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.request import urlopen

from local_ai_dictation.audio import downmix_pcm16_to_mono, resample_pcm16_mono
from local_ai_dictation.errors import MODEL_IMPORT_FAILED, ModelError
from local_ai_dictation.types import TranscriptionResult

RELEASE_TAG = "v0.2.0"
RELEASE_URL = f"https://github.com/spelabs-ai/tstt/releases/download/{RELEASE_TAG}"
BINARY_FILE = "tstt-linux-x86_64"
MODEL_FILE = "accurate.q8.tstt"
LICENSE_FILE = "MODELS-LICENSE.txt"
# From the release's SHA256SUMS; a download that does not match is discarded.
RELEASE_SHA256 = {
    BINARY_FILE: "973d4a87634bb1aaa10a2db7342637620e4f2ec3cad1115b398ef16bf14ca840",
    MODEL_FILE: "2a817b96d9c9e134d413fbab0d6815bc95dd320a9bafb75f8d03434f04bfbc70",
    LICENSE_FILE: "78de8aa73ade91a4fc273e76c0722905732d4c47fa6f9fb19aae76b316fd2984",
}
MODEL_ID = f"spelabs-ai/tstt {RELEASE_TAG} {MODEL_FILE}"
SUPPORTED_MACHINE = "x86_64"
CPU_THREADS = 8
# The CLI reads 16 kHz PCM16 WAV only and does not resample.
MODEL_SAMPLE_RATE = 16000
_DOWNLOAD_TIMEOUT_S = 60
# A hung CLI fails the utterance before the bridge abandons it: this leaves 10 s
# of the bridge's 30 s stop wait for capture teardown and WAV preparation, and
# the time added per second of audio is less than the bridge adds. The CLI
# needed about 0.02 s per second of audio.
RUN_TIMEOUT_S = 20
RUN_TIMEOUT_PER_AUDIO_SECOND = 1.0
# How long close() lets a terminated CLI exit before it kills it.
_CLOSE_GRACE_S = 2
_CHUNK_BYTES = 1 << 20


def cache_dir(env: Mapping[str, str] | None = None) -> Path:
    source = os.environ if env is None else env
    xdg_cache_home = source.get("XDG_CACHE_HOME")
    root = (
        Path(xdg_cache_home).expanduser() if xdg_cache_home else Path.home() / ".cache"
    )
    return root / "local-ai-dictation" / "tstt" / RELEASE_TAG


def _download(name: str, destination: Path) -> None:
    """Fetch one release asset; it appears under its name only once verified.

    The file is written to a temporary name and renamed after its SHA256
    matches, so an interrupted or concurrent download never leaves a file
    that a later load would trust.
    """
    url = f"{RELEASE_URL}/{name}"
    expected = RELEASE_SHA256[name]
    handle, temporary = tempfile.mkstemp(prefix=f".{name}.", dir=destination.parent)
    try:
        digest = hashlib.sha256()
        with (
            os.fdopen(handle, "wb") as out,
            urlopen(url, timeout=_DOWNLOAD_TIMEOUT_S) as response,
        ):
            while chunk := response.read(_CHUNK_BYTES):
                digest.update(chunk)
                out.write(chunk)
        actual = digest.hexdigest()
        if actual != expected:
            raise RuntimeError(
                f"{name} from {url} has SHA256 {actual}, expected {expected}"
            )
        os.chmod(temporary, 0o755 if name == BINARY_FILE else 0o644)
        os.replace(temporary, destination)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _ensure_release(directory: Path) -> None:
    """Download missing release files and verify the cached ones against the pins.

    A cached file can have been changed or corrupted since its download, and
    the binary is executed, so each load hashes every file once.
    """
    directory.mkdir(parents=True, exist_ok=True)
    for name, expected in RELEASE_SHA256.items():
        path = directory / name
        if not path.is_file():
            _download(name, path)
            continue
        actual = _sha256(path)
        if actual != expected:
            raise RuntimeError(
                f"cached file {path} has SHA256 {actual}, expected {expected}; "
                f"delete {directory} to download the release again"
            )


def check_model_cache(env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Report whether the release files are cached, without downloading them.

    This checks presence only; load_engine verifies each file's SHA256.
    """
    directory = cache_dir(env)
    present = all((directory / name).is_file() for name in RELEASE_SHA256)
    return {
        "runtime": "tstt",
        "device": "cpu",
        "model_id": MODEL_ID,
        "revision": RELEASE_TAG,
        "file": MODEL_FILE,
        "cache_present": present,
        "cache_path": str(directory),
        "import_ready": platform.machine() == SUPPORTED_MACHINE,
    }


def _write_model_wav(source: Path, destination: Path) -> bool:
    """Write a 16 kHz mono copy of a WAV the CLI cannot read; False if it can."""
    try:
        with wave.open(str(source), "rb") as wav_file:
            channels = wav_file.getnchannels()
            sample_width = wav_file.getsampwidth()
            sample_rate = wav_file.getframerate()
            if sample_rate == MODEL_SAMPLE_RATE and sample_width == 2 and channels <= 2:
                return False
            frames = wav_file.readframes(wav_file.getnframes())
    except (EOFError, wave.Error) as exc:
        raise ValueError(f"cannot read WAV {source}: {exc}") from exc
    if sample_width != 2:
        raise ValueError(
            f"tstt input must be 16-bit PCM WAV: {source} has "
            f"{8 * sample_width}-bit samples"
        )
    mono = downmix_pcm16_to_mono(frames, channels)
    pcm16 = resample_pcm16_mono(mono, sample_rate, MODEL_SAMPLE_RATE)
    with wave.open(str(destination), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(MODEL_SAMPLE_RATE)
        wav_file.writeframes(pcm16)
    return True


class TsttEngine:
    def __init__(self, binary: Path, model: Path, *, threads: int) -> None:
        self._binary = binary
        self._model = model
        self._threads = threads
        self._device = "cpu"
        # The running CLIs, kept so that close() on another thread can stop them.
        self._lock = threading.Lock()
        self._processes: set[subprocess.Popen[str]] = set()
        self._closed = False

    def _run(self, path: Path) -> str:
        with wave.open(str(path), "rb") as wav_file:
            audio_seconds = wav_file.getnframes() / wav_file.getframerate()
        timeout = RUN_TIMEOUT_S + RUN_TIMEOUT_PER_AUDIO_SECOND * audio_seconds
        # An absolute path never starts with "-", so the CLI cannot read it
        # as an option.
        command = [
            str(self._binary),
            "-m",
            str(self._model),
            "-t",
            str(self._threads),
            os.path.abspath(path),
        ]
        with self._lock:
            if self._closed:
                raise RuntimeError(f"tstt engine was closed; {path} was not run")
            process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
            )
            self._processes.add(process)
        try:
            try:
                stdout, stderr = process.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                process.kill()
                process.communicate()
                raise RuntimeError(
                    f"tstt did not finish {path} within {timeout:.1f} s and was stopped"
                ) from None
        finally:
            with self._lock:
                self._processes.discard(process)
            if process.poll() is None:
                process.kill()
                process.wait()
        with self._lock:
            closed = self._closed
        if closed:
            raise RuntimeError(f"tstt engine was closed while transcribing {path}")
        if process.returncode != 0:
            raise RuntimeError(
                f"tstt exited with status {process.returncode} on {path}: "
                f"{stderr.strip()}"
            )
        return stdout.strip()

    def transcribe(self, audio: Sequence[str]) -> list[TranscriptionResult]:
        transcripts = []
        for item in audio:
            source = Path(item)
            with tempfile.TemporaryDirectory(prefix="local-ai-dictation-tstt-") as tmp:
                converted = Path(tmp) / "input-16k.wav"
                text = self._run(
                    converted if _write_model_wav(source, converted) else source
                )
            transcripts.append(TranscriptionResult(text=text, device=self._device))
        return transcripts

    def close(self) -> None:
        self.abort()

    def abort(self) -> None:
        """Stop the running CLIs, if any; later calls to transcribe fail.

        Safe to call from another thread while transcribe() waits, and bounded
        (bridge shutdown relies on both): each CLI is terminated, killed if it
        is still running after _CLOSE_GRACE_S, and the waiting call raises.
        """
        with self._lock:
            self._closed = True
            processes = list(self._processes)
        for process in processes:
            process.terminate()
        for process in processes:
            try:
                process.wait(timeout=_CLOSE_GRACE_S)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def load_engine() -> TsttEngine:
    try:
        machine = platform.machine()
        if machine != SUPPORTED_MACHINE:
            raise RuntimeError(
                f"the tstt {RELEASE_TAG} release has no Linux binary for {machine}"
            )
        directory = cache_dir()
        _ensure_release(directory)
        threads = min(CPU_THREADS, os.cpu_count() or 1)
        return TsttEngine(
            directory / BINARY_FILE, directory / MODEL_FILE, threads=threads
        )
    except Exception as exc:
        raise ModelError(
            MODEL_IMPORT_FAILED, f"Could not load tstt Accurate: {exc}"
        ) from exc
