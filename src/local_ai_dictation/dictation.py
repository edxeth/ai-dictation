#!/usr/bin/env python3
"""Interactive dictation flow for AI Dictation."""

from __future__ import annotations

import argparse
import atexit
import importlib
import io
import logging
import os
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import warnings
import wave
from contextlib import nullcontext
from typing import Any, Callable

from local_ai_dictation.audio import (
    VAD_FRAME_SAMPLES,
    VAD_SAMPLE_RATE,
    Pcm16StreamConverter,
    build_vad_backend,
    fallback_input_device_id,
    has_probable_speech,
    list_input_devices,
    pulse_default_source_spec,
    record_until_vad_stop,
    resample_pcm16_mono,
    resolve_input_device_id,
    resolve_input_sample_rate,
)
from local_ai_dictation.backend_state import (
    BACKEND_LABELS,
    BACKEND_ORDER,
    KESTREL_BACKENDS,
    MODEL_ENGINE_BACKENDS,
)
from local_ai_dictation.config import resolve_config
from local_ai_dictation.errors import (
    AUDIO_BACKEND_UNREACHABLE,
    MODEL_IMPORT_FAILED,
    MODEL_TRANSCRIBE_FAILED,
    AudioError,
    ExitCode,
    ModelError,
)
from local_ai_dictation.gpu import nvidia_driver_loaded
from local_ai_dictation.output import emit_transcription_result
from local_ai_dictation.types import (
    DictationConfig,
    TranscriptionEngine,
    TranscriptionResult,
)

_shutdown_event = threading.Event()
_bridge_stop_event = threading.Event()
_old_stdout = None
_stderr_fd = None
_devnull_fd = None


def _cleanup_handler() -> None:
    _shutdown_event.set()


atexit.register(_cleanup_handler)


def _signal_handler(signum, frame) -> None:  # pragma: no cover - signal plumbing
    if hasattr(signal, "SIGUSR1") and signum == signal.SIGUSR1:
        _bridge_stop_event.set()
        return
    _shutdown_event.set()


signal.signal(signal.SIGINT, _signal_handler)
signal.signal(signal.SIGTERM, _signal_handler)
if hasattr(signal, "SIGUSR1"):
    signal.signal(signal.SIGUSR1, _signal_handler)


def _no_kbi_traceback(exc_type, exc, tb) -> None:
    if exc_type is KeyboardInterrupt:
        return
    sys.__excepthook__(exc_type, exc, tb)


sys.excepthook = _no_kbi_traceback


HELP_DESC = "AI Dictation with selectable Whisper, Parakeet, Bark, or Willow backends."
HELP_EPILOG = """Examples:
  local-ai-dictation dictation
  local-ai-dictation dictation --backend whisper
  local-ai-dictation dictation --debug
  local-ai-dictation dictation --cpu
  local-ai-dictation dictation --list-devices
  local-ai-dictation dictation --input-device 2
"""


def add_cli_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument(
        "--backend",
        choices=list(BACKEND_ORDER),
        default=None,
        help="Select the transcription backend",
    )
    parser.add_argument(
        "-d",
        "--debug",
        action="store_true",
        default=None,
        help="Verbose diagnostics: device, timings, GPU memory (logs to file unless --log-file=-)",
    )
    parser.add_argument(
        "--cpu", action="store_true", default=None, help="Force CPU inference"
    )
    parser.add_argument(
        "--vad",
        action="store_true",
        default=None,
        help="Enable VAD-driven auto-stop when supported by the runtime",
    )
    parser.add_argument(
        "--max-silence-ms",
        type=int,
        default=None,
        help="Silence duration required before VAD auto-stop becomes eligible",
    )
    parser.add_argument(
        "--min-speech-ms",
        type=int,
        default=None,
        help="Minimum cumulative voiced duration before VAD stop can trigger",
    )
    parser.add_argument(
        "--vad-mode",
        type=int,
        choices=[0, 1, 2, 3],
        default=None,
        help="WebRTC-VAD aggressiveness",
    )
    parser.add_argument(
        "--format",
        choices=["text", "json"],
        default=None,
        help="Transcript output format",
    )
    parser.add_argument(
        "--output-file",
        default=None,
        help="Optional transcript output file path",
    )
    parser.add_argument(
        "--clipboard",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable clipboard copy",
    )
    parser.add_argument(
        "--log-file",
        default="transcriber.debug.log",
        help="Debug log file (use '-' for stderr)",
    )
    parser.add_argument(
        "--list-devices", action="store_true", help="List audio input devices and exit"
    )
    parser.add_argument(
        "--input-device",
        type=str,
        default=None,
        help="PyAudio input device index or exact device name",
    )
    parser.add_argument(
        "--bridge-mode",
        action="store_true",
        default=False,
        help=argparse.SUPPRESS,
    )
    return parser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="local-ai-dictation dictation",
        description=HELP_DESC,
        epilog=HELP_EPILOG,
        formatter_class=argparse.RawTextHelpFormatter,
    )
    return add_cli_arguments(parser)


def configure_logging(config: DictationConfig, *, status_stream=None) -> None:
    if config.debug:
        if config.log_file != "-":
            try:
                if os.path.exists(config.log_file):
                    os.remove(config.log_file)
            except Exception:
                pass
            logging.basicConfig(
                filename=config.log_file,
                filemode="w",
                level=logging.DEBUG,
                force=True,
            )
            print(f"Debug logs -> {config.log_file}", file=status_stream or sys.stdout)
        else:
            logging.basicConfig(level=logging.DEBUG, force=True)
    else:
        logging.basicConfig(level=logging.WARNING, force=True)


def redirect_library_loggers_to_root_file() -> None:
    names = [
        "",
        "urllib3",
        "huggingface_hub",
    ]
    for name in names:
        logger = logging.getLogger(name)
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
        logger.propagate = True
        logger.setLevel(logging.DEBUG)


def _silence_start() -> None:
    global _old_stdout, _stderr_fd, _devnull_fd
    _old_stdout = sys.stdout
    sys.stdout = io.StringIO()
    _stderr_fd = os.dup(2)
    _devnull_fd = os.open(os.devnull, os.O_WRONLY)
    os.dup2(_devnull_fd, 2)


def _silence_stop() -> None:
    global _old_stdout, _stderr_fd, _devnull_fd
    if _old_stdout is not None:
        sys.stdout = _old_stdout
        _old_stdout = None
    if _stderr_fd is not None:
        os.dup2(_stderr_fd, 2)
        os.close(_stderr_fd)
        _stderr_fd = None
    if _devnull_fd is not None:
        os.close(_devnull_fd)
        _devnull_fd = None


class SilentSTDERR:
    def __enter__(self):
        self.old_stderr = os.dup(2)
        self.devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(self.devnull, 2)
        return self

    def __exit__(self, *args):
        os.dup2(self.old_stderr, 2)
        os.close(self.old_stderr)
        os.close(self.devnull)


class _silence_context:
    def __enter__(self):
        _silence_start()
        return self

    def __exit__(self, *exc):
        _silence_stop()
        return False


def _status_stream(config: DictationConfig):
    return sys.stderr if config.format == "json" else sys.stdout


def spinner_animation(stop_event: threading.Event, prefix: str, stream=None) -> None:
    stream = stream or sys.stdout
    chars = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
    idx = 0
    try:
        while not stop_event.is_set() and not _shutdown_event.is_set():
            stream.write(f"\r{prefix} {chars[idx % len(chars)]}")
            stream.flush()
            idx += 1
            time.sleep(0.1)
    finally:
        stream.write("\033[2K\r")
        stream.flush()


def wait_for_enter_interruptible(show_prompt: bool = False, *, stream=None) -> bool:
    prompt_stream = stream or sys.stdout
    if show_prompt:
        prompt_stream.write("Press ENTER to start recording (Ctrl+C to exit)...\n")
        prompt_stream.flush()
    while not _shutdown_event.is_set():
        readable, _, _ = select.select([sys.stdin], [], [], 0.1)
        if readable:
            sys.stdin.readline()
            return True
    return False


def _manual_stop_requested(timeout: float = 0.0) -> bool:
    readable, _, _ = select.select([sys.stdin], [], [], timeout)
    if readable:
        sys.stdin.readline()
        return True
    return False


def save_audio(audio_data: bytes, filename: str, sample_rate: int = 16000) -> None:
    with wave.open(filename, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(audio_data)


def _load_runtime_dependencies(backend: str, debug: bool):
    if not debug:
        _silence_start()
    try:
        if backend in MODEL_ENGINE_BACKENDS:
            runtime_module = importlib.import_module("local_ai_dictation.model")
        elif backend == "whisper":
            runtime_module = importlib.import_module("faster_whisper")
        elif backend == "willow":
            runtime_module = importlib.import_module("local_ai_dictation.willow")
        else:
            raise ValueError(f"Unsupported backend: {backend}")
        pyaudio = importlib.import_module("pyaudio")
        pyperclip = importlib.import_module("pyperclip")
        torch = importlib.import_module("torch")
    finally:
        if not debug:
            _silence_stop()

    warnings.filterwarnings("ignore")
    return runtime_module, pyaudio, pyperclip, torch


def list_devices(pyaudio_module: Any) -> int:
    try:
        devices = list_input_devices(pyaudio_module)
        print("Input devices:")
        for device in devices:
            default_marker = " default" if device.is_default_candidate else ""
            print(
                f"- id={device.id} name='{device.name}' rate={device.default_sample_rate}Hz host_api={device.host_api}{default_marker}"
            )
        return int(ExitCode.OK)
    except Exception as exc:
        error = AudioError(AUDIO_BACKEND_UNREACHABLE, str(exc))
        print(f"Error listing devices: {error}")
        return int(ExitCode.ERROR)


def _looks_like_missing_default_output_device(exc: Exception) -> bool:
    lowered = str(exc).lower()
    return "no default output device" in lowered or "default output device" in lowered


STOP_CAPTURE_DRAIN_SECONDS = 0.15
MAX_CAPTURE_TAIL_SECONDS = 0.6
PAREC_LATENCY_MSEC = 40
PAREC_PROCESS_TIME_MSEC = 20
PW_RECORD_LATENCY = "10ms"
PCM_STREAM_CHUNK_SAMPLES = 512


class _CaptureTail:
    """Check only new mono audio after manual stop, never the full recording."""

    def __init__(self, chunks: list[bytes], sample_rate: int):
        self.chunks = chunks
        self.sample_rate = sample_rate
        self.start = len(chunks)
        now = time.monotonic()
        self.check_at = now + STOP_CAPTURE_DRAIN_SECONDS
        self.limit = now + MAX_CAPTURE_TAIL_SECONDS

    def finished(self) -> bool:
        now = time.monotonic()
        if now >= self.limit:
            return True
        if now < self.check_at:
            return False
        # A fresh 150 ms window lets a word span the stop press without
        # keeping the mic open indefinitely in a noisy room.
        window = b"".join(self.chunks[self.start :])[
            -int(self.sample_rate * 0.15) * 2 :
        ]
        if not has_probable_speech(window, self.sample_rate, min_voiced_ms=30):
            return True
        self.check_at = now + 0.06
        return False


class CaptureStartError(RuntimeError):
    """A capture command ended before it delivered any audio."""


class CaptureInterruptedError(RuntimeError):
    """A capture command ended on its own after it delivered audio."""


def _subprocess_capture_applies(config: DictationConfig) -> bool:
    return os.name == "posix" and not config.vad and config.input_device is None


def capture_sample_rate_for(config: DictationConfig, pyaudio_module: Any) -> int:
    """Return the sample rate to request from record_audio_interruptible.

    The pw-record and parec paths deliver any requested rate, so they record
    at the model rate and skip the source format lookup, which costs time
    before the stream starts.
    """
    if config.vad:
        return VAD_SAMPLE_RATE
    if _subprocess_capture_applies(config) and any(
        shutil.which(name) for name in ("pw-record", "parec")
    ):
        return VAD_SAMPLE_RATE
    return resolve_input_sample_rate(config.input_device, pyaudio_module)


def _record_audio_from_process(
    command: list[str],
    *,
    capture_sample_rate: int,
    capture_channels: int,
    sample_rate: int,
    stop_requested: Callable[[], bool],
    status_stream=None,
    on_audio_chunk: Callable[[bytes], None] | None = None,
    fallback: bool = False,
) -> bytes | None:
    """Read raw PCM16 from a capture command until a stop is requested.

    Drain queued audio and allow a bounded extension for a final word.
    """
    stream_converter = Pcm16StreamConverter(
        capture_sample_rate, capture_channels, sample_rate
    )

    # A fallback that would open the device after the stop press would record
    # speech that came after it; a stop during a slow probe counts too.
    if fallback and stop_requested():
        return None
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        # A buffered read waits for 4096 bytes (128 ms at 16 kHz mono).
        bufsize=0,
    )
    if process.stdout is None:
        process.kill()
        process.wait(timeout=5)
        raise RuntimeError(f"{command[0]} stdout is unavailable")

    chunks: list[bytes] = []
    reader_errors: list[Exception] = []
    tail: _CaptureTail | None = None
    closed = threading.Event()

    def _reader() -> None:
        pending = bytearray()
        try:
            while data := process.stdout.read(4096):
                if closed.is_set() or (
                    tail is not None and time.monotonic() >= tail.limit
                ):
                    break
                converted = stream_converter.convert(data)
                if not converted:
                    continue
                if not chunks:
                    print("🎤 Recording...", file=status_stream, flush=True)
                chunks.append(converted)
                if on_audio_chunk is not None:
                    # Send the first samples immediately. Batch subsequent
                    # short pipe reads so a pending Willow handshake has the
                    # same queue headroom as the 512-sample PyAudio path.
                    pending.extend(converted)
                    if len(chunks) == 1 or len(pending) >= PCM_STREAM_CHUNK_SAMPLES * 2:
                        on_audio_chunk(bytes(pending))
                        pending.clear()
            if pending and on_audio_chunk is not None:
                on_audio_chunk(bytes(pending))
        except Exception as exc:
            reader_errors.append(exc)

    reader_thread = threading.Thread(target=_reader, daemon=True)
    reader_thread.start()

    exit_status: int | None = None
    try:
        while not _shutdown_event.is_set():
            if reader_errors:
                break
            if tail is None and stop_requested():
                tail = _CaptureTail(chunks, sample_rate)
            elif tail is not None and tail.finished():
                break
            exit_status = process.poll()
            if exit_status is not None:
                break
            time.sleep(0.01)
    finally:
        # A child can keep writing while we wait for SIGINT or SIGTERM.
        # Only data already accepted by the reader belongs to this session.
        if tail is not None or _shutdown_event.is_set():
            closed.set()
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=2)
        reader_thread.join(timeout=2)
        process.stdout.close()

    if reader_errors:
        raise reader_errors[0]
    if exit_status not in {None, 0}:
        if not chunks:
            raise CaptureStartError(
                f"{command[0]} exited with status {exit_status} before it delivered audio"
            )
        raise CaptureInterruptedError(
            f"{command[0]} exited with status {exit_status} during the recording"
        )
    stream_converter.finish()
    return b"".join(chunks) or None


def _record_audio_with_pw_record(
    sample_rate: int,
    *,
    stop_requested: Callable[[], bool],
    status_stream=None,
    on_audio_chunk: Callable[[bytes], None] | None = None,
    fallback: bool = False,
) -> bytes | None:
    """Capture the default source through native PipeWire.

    PipeWire converts to the model rate in mono, so no format lookup runs
    before the stream starts. Native capture delivers the first samples
    sooner than parec through pipewire-pulse.
    """
    pw_record_path = shutil.which("pw-record")
    if pw_record_path is None:
        raise RuntimeError("pw-record is unavailable")
    # Even with an unbuffered Python pipe, pw-record's own stdio can
    # hold 4096 bytes before the first write (128 ms at 16 kHz).
    stdbuf = shutil.which("stdbuf")
    prefix = [stdbuf, "-o0"] if stdbuf else []
    return _record_audio_from_process(
        [
            *prefix,
            pw_record_path,
            "--raw",
            "--format",
            "s16",
            "--rate",
            str(sample_rate),
            "--channels",
            "1",
            "--latency",
            PW_RECORD_LATENCY,
            "-",
        ],
        capture_sample_rate=sample_rate,
        capture_channels=1,
        sample_rate=sample_rate,
        stop_requested=stop_requested,
        status_stream=status_stream,
        on_audio_chunk=on_audio_chunk,
        fallback=fallback,
    )


def _record_audio_with_parec(
    sample_rate: int,
    *,
    stop_requested: Callable[[], bool],
    status_stream=None,
    on_audio_chunk: Callable[[bytes], None] | None = None,
    fallback: bool = False,
) -> bytes | None:
    parec_path = shutil.which("parec")
    if parec_path is None:
        raise RuntimeError("parec is unavailable")

    default_spec = pulse_default_source_spec()
    capture_sample_rate = default_spec[0] if default_spec is not None else sample_rate
    capture_channels = default_spec[1] if default_spec is not None else 1
    if on_audio_chunk is not None and capture_channels not in {1, 2}:
        raise ValueError(f"Unsupported channel count for downmix: {capture_channels}")
    return _record_audio_from_process(
        [
            parec_path,
            "--device=@DEFAULT_SOURCE@",
            "--raw",
            "--format=s16le",
            "--rate",
            str(capture_sample_rate),
            "--channels",
            str(capture_channels),
            f"--latency-msec={PAREC_LATENCY_MSEC}",
            f"--process-time-msec={PAREC_PROCESS_TIME_MSEC}",
        ],
        capture_sample_rate=capture_sample_rate,
        capture_channels=capture_channels,
        sample_rate=sample_rate,
        stop_requested=stop_requested,
        status_stream=status_stream,
        on_audio_chunk=on_audio_chunk,
        fallback=fallback,
    )


def record_audio_interruptible(
    config: DictationConfig,
    pyaudio_module: Any,
    sample_rate: int = 16000,
    *,
    stop_requested: Callable[[], bool] | None = None,
    status_stream=None,
    on_audio_chunk: Callable[[bytes], None] | None = None,
) -> bytes | None:
    status_stream = status_stream or _status_stream(config)
    frames_per_buffer = (
        VAD_FRAME_SAMPLES
        if config.vad
        else (PCM_STREAM_CHUNK_SAMPLES if on_audio_chunk is not None else 1024)
    )
    if _subprocess_capture_applies(config):
        capture_stop_requested = stop_requested or (
            lambda: _shutdown_event.is_set() or _manual_stop_requested()
        )
        # Native PipeWire first: it starts capturing sooner than parec, which
        # matters when speech begins right after the hotkey. parec covers
        # PulseAudio-only systems such as WSLg; PyAudio covers the rest.
        subprocess_attempted = False
        for command_name, capture in (
            ("pw-record", _record_audio_with_pw_record),
            ("parec", _record_audio_with_parec),
        ):
            if shutil.which(command_name) is None:
                continue
            stream_started = False

            def _forward_audio(data: bytes) -> None:
                nonlocal stream_started
                if on_audio_chunk is not None:
                    on_audio_chunk(data)
                    stream_started = True

            try:
                capture_kwargs: dict[str, Any] = {
                    "stop_requested": capture_stop_requested,
                    "status_stream": status_stream,
                }
                if on_audio_chunk is not None:
                    capture_kwargs["on_audio_chunk"] = _forward_audio
                if subprocess_attempted:
                    capture_kwargs["fallback"] = True
                subprocess_attempted = True
                return capture(sample_rate, **capture_kwargs)
            except Exception as exc:
                if stream_started or isinstance(exc, CaptureInterruptedError):
                    raise
                if config.debug:
                    print(f"{command_name} capture fallback: {exc}", file=status_stream)
                # A fallback started after the stop press would record speech
                # that came after it.
                if capture_stop_requested():
                    return None

    try:
        requested_input_device_id = resolve_input_device_id(
            config.input_device, pyaudio_module
        )
    except ValueError as exc:
        error = AudioError(AUDIO_BACKEND_UNREACHABLE, str(exc))
        print(f"❌ Audio error: {error}", file=status_stream)
        return None

    # PyAudio as a fallback for the subprocess capture: the caller asked for
    # the model rate, which the device may not support, so open the device at
    # its own rate and convert.
    device_sample_rate = sample_rate
    if _subprocess_capture_applies(config):
        if capture_stop_requested():
            return None
        device_sample_rate = resolve_input_sample_rate(
            config.input_device, pyaudio_module, fallback=sample_rate
        )

    ctx = SilentSTDERR() if not config.debug else nullcontext()
    with ctx:
        pa = pyaudio_module.PyAudio()
        try:
            stream = pa.open(
                format=pyaudio_module.paInt16,
                channels=1,
                rate=device_sample_rate,
                input=True,
                input_device_index=requested_input_device_id,
                frames_per_buffer=frames_per_buffer,
            )
        except Exception as exc:
            if (
                requested_input_device_id is None
                and _looks_like_missing_default_output_device(exc)
            ):
                try:
                    fallback_devices = list_input_devices(pyaudio_module)
                    fallback_device_id = fallback_input_device_id(fallback_devices)
                    if fallback_device_id is not None:
                        stream = pa.open(
                            format=pyaudio_module.paInt16,
                            channels=1,
                            rate=device_sample_rate,
                            input=True,
                            input_device_index=fallback_device_id,
                            frames_per_buffer=frames_per_buffer,
                        )
                    else:
                        raise exc
                except Exception:
                    error = AudioError(AUDIO_BACKEND_UNREACHABLE, str(exc))
                    print(f"❌ Audio error: {error}", file=status_stream)
                    try:
                        pa.terminate()
                    except Exception:
                        pass
                    return None
            else:
                error = AudioError(AUDIO_BACKEND_UNREACHABLE, str(exc))
                print(f"❌ Audio error: {error}", file=status_stream)
                try:
                    pa.terminate()
                except Exception:
                    pass
                return None

    audio_data: bytes | None = None
    ready = False

    def receive(data: bytes) -> None:
        nonlocal ready
        if not ready:
            print("🎤 Recording...", file=status_stream, flush=True)
            ready = True
        if on_audio_chunk is not None:
            on_audio_chunk(data)

    if stop_requested is None:

        def stop_requested() -> bool:
            return _shutdown_event.is_set() or _manual_stop_requested()

    ctx = SilentSTDERR() if not config.debug else nullcontext()
    with ctx:
        try:
            if config.vad:
                try:
                    vad_backend = build_vad_backend(config.vad_mode)
                except Exception as exc:
                    error = AudioError(
                        AUDIO_BACKEND_UNREACHABLE, f"WebRTC VAD unavailable: {exc}"
                    )
                    print(f"❌ Audio error: {error}", file=status_stream)
                    return None

                audio_data = record_until_vad_stop(
                    stream,
                    vad=vad_backend,
                    stop_requested=stop_requested,
                    min_speech_ms=config.min_speech_ms,
                    max_silence_ms=config.max_silence_ms,
                    sample_rate=sample_rate,
                    frame_samples=VAD_FRAME_SAMPLES,
                    on_audio_chunk=receive,
                )
            else:
                frames: list[bytes] = []
                tail: _CaptureTail | None = None
                rate_converter = (
                    Pcm16StreamConverter(device_sample_rate, 1, sample_rate)
                    if device_sample_rate != sample_rate
                    else None
                )
                while not _shutdown_event.is_set():
                    if tail is None and stop_requested():
                        tail = _CaptureTail(frames, sample_rate)
                    elif tail is not None and tail.finished():
                        break
                    data = stream.read(frames_per_buffer, exception_on_overflow=False)
                    if rate_converter is not None:
                        data = rate_converter.convert(data)
                    if not data:
                        continue
                    frames.append(data)
                    receive(data)
                audio_data = b"".join(frames)
        finally:
            stream.stop_stream()
            stream.close()
            pa.terminate()

    return audio_data or None


def _load_model(
    config: DictationConfig,
    runtime_module: Any,
    torch_module: Any,
    *,
    status_stream=None,
) -> tuple[TranscriptionEngine, bool, float, float]:
    stop_spinner = threading.Event()
    spinner_thread = threading.Thread(
        target=spinner_animation,
        args=(stop_spinner, "⏳ Loading model"),
        kwargs={"stream": status_stream or _status_stream(config)},
        daemon=True,
    )
    spinner_thread.start()

    load_ctx = nullcontext() if config.debug else _silence_context()
    start = time.perf_counter()
    try:
        with load_ctx:
            if config.backend == "whisper":
                from local_ai_dictation.whisper import WHISPER_MODEL_ID, WhisperEngine

                use_cuda = (
                    nvidia_driver_loaded()
                    and torch_module.cuda.is_available()
                    and not config.cpu
                )
                device = "cuda" if use_cuda else "cpu"
                compute_type = "float16" if use_cuda else "int8"
                model = WhisperEngine(
                    runtime_module.WhisperModel(
                        WHISPER_MODEL_ID, device=device, compute_type=compute_type
                    ),
                    device=device,
                    compute_type=compute_type,
                    model_id=WHISPER_MODEL_ID,
                )
            elif config.backend in MODEL_ENGINE_BACKENDS:
                model = runtime_module.load_engine(config)
                # Cohere's "dgpu" is the NVIDIA GPU over Vulkan, not CUDA:
                # torch holds none of its memory.
                use_cuda = model._device == "cuda"
            elif config.backend == "willow":
                model = runtime_module.WillowEngine.from_config(config)
                use_cuda = False
            else:
                raise ValueError(f"Unsupported backend: {config.backend}")
    except ModelError:
        # Already coded; wrapping it would repeat the code in its message.
        raise
    except Exception as exc:
        raise ModelError(MODEL_IMPORT_FAILED, str(exc)) from exc
    finally:
        end = time.perf_counter()
        stop_spinner.set()
        spinner_thread.join()

    return model, use_cuda, start, end


def _transcribe_once(
    config: DictationConfig,
    model: TranscriptionEngine,
    audio_data: bytes,
    sample_rate: int,
    *,
    status_stream=None,
) -> tuple[TranscriptionResult, str, float, float]:
    start = time.perf_counter()
    if not has_probable_speech(audio_data, sample_rate, vad_mode=config.vad_mode):
        return (
            TranscriptionResult(
                text="", metadata={"backend": config.backend, "silence_filtered": True}
            ),
            "",
            start,
            time.perf_counter(),
        )

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        save_audio(audio_data, tmp.name, sample_rate=sample_rate)
        temp_path = tmp.name

    stop_spinner = threading.Event()
    spinner_thread = threading.Thread(
        target=spinner_animation,
        args=(stop_spinner, "🤖 Generating..."),
        kwargs={"stream": status_stream or _status_stream(config)},
        daemon=True,
    )
    spinner_thread.start()

    infer_ctx = nullcontext() if config.debug else _silence_context()
    succeeded = False
    try:
        with infer_ctx:
            result = model.transcribe([temp_path])
        device = None
        metadata: dict[str, Any] = {"backend": config.backend}
        if isinstance(result, list) and result:
            first = result[0]
            transcript_text = getattr(
                first, "text", first if isinstance(first, str) else str(first)
            )
            if isinstance(first, TranscriptionResult):
                device = first.device
                metadata.update(first.metadata)
        else:
            transcript_text = str(result)
        transcription = TranscriptionResult(
            text=transcript_text, device=device, metadata=metadata
        )
        succeeded = True
    except ModelError:
        # Already coded; wrapping it would repeat the code in its message.
        raise
    except Exception as exc:
        raise ModelError(MODEL_TRANSCRIBE_FAILED, str(exc)) from exc
    finally:
        stop_spinner.set()
        spinner_thread.join()
        if not succeeded:
            # The caller never receives the path of a failed run.
            try:
                os.unlink(temp_path)
            except FileNotFoundError:
                pass
    truncated = metadata.get("truncated")
    if truncated:
        # Printed after the silenced inference, so the user sees it.
        print(
            f"⚠️ Transcript cut short ({truncated}); kept the text decoded so far",
            file=status_stream or _status_stream(config),
            flush=True,
        )
    return transcription, temp_path, start, time.perf_counter()


def _run_bridge_controlled_dictation(
    config: DictationConfig,
    *,
    pyaudio_module: Any,
    pyperclip_module: Any,
    runtime_module: Any,
    torch_module: Any,
) -> int:
    status_stream = _status_stream(config)
    _bridge_stop_event.clear()

    try:
        model, _use_cuda, _load_start, _load_end = _load_model(
            config, runtime_module, torch_module
        )
    except ModelError as exc:
        print(f"❌ Error: {exc}", file=status_stream)
        return int(ExitCode.ERROR)

    if _shutdown_event.is_set():
        return int(ExitCode.OK)

    capture_sample_rate = capture_sample_rate_for(config, pyaudio_module)
    audio_data = record_audio_interruptible(
        config,
        pyaudio_module,
        sample_rate=capture_sample_rate,
        stop_requested=lambda: _shutdown_event.is_set() or _bridge_stop_event.is_set(),
    )

    if _shutdown_event.is_set():
        return int(ExitCode.OK)

    if not audio_data:
        emit_transcription_result(
            TranscriptionResult(text=""),
            config,
            pyperclip_module=pyperclip_module,
            status_stream=status_stream,
        )
        return int(ExitCode.OK)

    try:
        infer_sample_rate = VAD_SAMPLE_RATE
        prepared_audio_data = resample_pcm16_mono(
            audio_data, capture_sample_rate, infer_sample_rate
        )
        transcription, temp_path, _infer_start, _infer_end = _transcribe_once(
            config, model, prepared_audio_data, infer_sample_rate
        )
    except ModelError as exc:
        print(f"❌ Error: {exc}", file=status_stream)
        return int(ExitCode.ERROR)

    emit_transcription_result(
        transcription,
        config,
        pyperclip_module=pyperclip_module,
        status_stream=status_stream,
    )

    try:
        os.unlink(temp_path)
    except Exception:
        pass

    return int(ExitCode.OK)


def run_dictation(args: argparse.Namespace) -> int:
    config = resolve_config(args, env=os.environ)
    status_stream = _status_stream(config)
    configure_logging(config, status_stream=status_stream)
    print("Starting...", file=status_stream, flush=True)

    runtime_module, pyaudio_module, pyperclip_module, torch_module = (
        _load_runtime_dependencies(
            config.backend,
            config.debug,
        )
    )

    if config.list_devices:
        return list_devices(pyaudio_module)

    if config.debug and config.log_file != "-":
        redirect_library_loggers_to_root_file()

    if bool(getattr(args, "bridge_mode", False)):
        return _run_bridge_controlled_dictation(
            config,
            pyaudio_module=pyaudio_module,
            pyperclip_module=pyperclip_module,
            runtime_module=runtime_module,
            torch_module=torch_module,
        )

    try:
        model, use_cuda, load_start, load_end = _load_model(
            config, runtime_module, torch_module
        )
    except ModelError as exc:
        print(f"❌ Error: {exc}", file=status_stream)
        return int(ExitCode.ERROR)

    if _shutdown_event.is_set():
        return int(ExitCode.OK)

    if config.backend == "whisper":
        print("🚀 LOCAL AI DICTATION · WHISPER DISTIL LARGE V3.5", file=status_stream)
    elif config.backend in MODEL_ENGINE_BACKENDS:
        label = BACKEND_LABELS[config.backend].upper()
        print(f"🚀 LOCAL AI DICTATION · {label}", file=status_stream)
    else:
        print(
            "☁️ LOCAL AI DICTATION · WILLOW VOICE FRONTIER (SERVER-SELECTED)",
            file=status_stream,
        )
    if nvidia_driver_loaded() and torch_module.cuda.is_available():
        print(f"✅ GPU: {torch_module.cuda.get_device_name(0)}", file=status_stream)
    print("=" * 60, file=status_stream)
    print("📝 Press ENTER to start → Speak → Press ENTER to stop", file=status_stream)
    print("   Ctrl+C to exit", file=status_stream)
    print("=" * 60 + "\n", file=status_stream)

    if config.debug:
        print(f"Backend: {config.backend}", file=status_stream)
        if config.backend == "willow":
            print("Model device: Willow Voice cloud", file=status_stream)
        else:
            print(
                f"Model device: {getattr(model, '_device', 'unknown')}",
                file=status_stream,
            )
        if config.backend == "whisper":
            print(
                f"Compute type: {getattr(model, '_compute_type', 'unknown')}",
                file=status_stream,
            )
        elif use_cuda and nvidia_driver_loaded():
            capability = torch_module.cuda.get_device_capability()
            print(
                f"CUDA capability: {capability[0]}.{capability[1]}", file=status_stream
            )
            print(
                f"GPU alloc (MiB) after load: {torch_module.cuda.memory_allocated() / 1024**2:.2f}",
                file=status_stream,
            )
        print(f"Model load time: {load_end - load_start:.3f}s", file=status_stream)

    next_wait_shows_prompt = False

    try:
        while not _shutdown_event.is_set():
            if not wait_for_enter_interruptible(
                show_prompt=next_wait_shows_prompt,
                stream=status_stream,
            ):
                break

            capture_sample_rate = capture_sample_rate_for(config, pyaudio_module)
            record_start = time.perf_counter()
            audio_data = record_audio_interruptible(
                config, pyaudio_module, sample_rate=capture_sample_rate
            )
            record_end = time.perf_counter()

            if not audio_data or _shutdown_event.is_set():
                break

            try:
                infer_sample_rate = VAD_SAMPLE_RATE
                prepared_audio_data = resample_pcm16_mono(
                    audio_data, capture_sample_rate, infer_sample_rate
                )
                transcription, temp_path, infer_start, infer_end = _transcribe_once(
                    config, model, prepared_audio_data, infer_sample_rate
                )
            except ModelError as exc:
                print(f"❌ Error: {exc}", file=status_stream)
                next_wait_shows_prompt = True
                continue

            if _shutdown_event.is_set():
                try:
                    os.unlink(temp_path)
                except Exception:
                    pass
                break

            emit_transcription_result(
                transcription,
                config,
                pyperclip_module=pyperclip_module,
                status_stream=status_stream,
            )

            if config.debug:
                seconds = len(audio_data) / (2 * capture_sample_rate)
                print(
                    f"Audio length: {seconds:.2f}s | Record: {record_end - record_start:.3f}s | Infer: {infer_end - infer_start:.3f}s",
                    file=status_stream,
                )
                if (
                    use_cuda
                    and config.backend in KESTREL_BACKENDS
                    and nvidia_driver_loaded()
                ):
                    print(
                        f"GPU alloc (MiB) after infer: {torch_module.cuda.memory_allocated() / 1024**2:.2f}",
                        file=status_stream,
                    )

            try:
                os.unlink(temp_path)
            except Exception:
                pass

            next_wait_shows_prompt = True

        return int(ExitCode.OK)
    except KeyboardInterrupt:
        return int(ExitCode.OK)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    namespace = parser.parse_args(sys.argv[1:] if argv is None else argv)
    return run_dictation(namespace)


if __name__ == "__main__":
    raise SystemExit(main())
