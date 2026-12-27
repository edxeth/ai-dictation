"""Serve one PyTorch backend to the Blood app over stdin and stdout.

Started as ``python -m local_ai_dictation.helper``, only when a backend that needs
PyTorch is selected. The protocol is documented in blood/pkg/pyhelper/README.md.
"""

from __future__ import annotations

import contextlib
import fcntl
import io
import json
import os
import queue
import struct
import threading
import wave
from typing import Any, BinaryIO

from local_ai_dictation.errors import (
    CUDA_UNAVAILABLE,
    MODEL_IMPORT_FAILED,
    MODEL_TRANSCRIBE_FAILED,
    ModelError,
)
from local_ai_dictation.gpu import nvidia_driver_loaded
from local_ai_dictation.types import DictationConfig

LOAD, WARMUP, AUDIO, FINISH, CANCEL, CHECK = range(1, 7)
# Audio that is sent while it is recorded has this rate, as whisper.py needs it.
STREAM_SAMPLE_RATE = 16000
_REQUEST_HEADER = struct.Struct("<IB")
_SAMPLE_RATE = struct.Struct("<I")
_REPLY_HEADER = struct.Struct("<I")
# The kernel's default limit for one pipe: 32 seconds of 16 kHz audio.
_PIPE_BYTES = 1 << 20


class _KestrelRecording:
    def __init__(self, engine: Any) -> None:
        self._runtime = engine._runtime
        self._pcm = bytearray()

    def add(self, pcm: bytes) -> None:
        self._pcm += pcm

    def finish(self, sample_rate: int, pcm: bytes) -> str:
        self._pcm += pcm
        encoded = io.BytesIO()
        with wave.open(encoded, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(sample_rate)
            wav_file.writeframes(self._pcm)
        # Not ParakeetTdtEngine.transcribe: it takes only file paths, and a killed
        # helper would leave the user's speech behind in a file.
        (result,) = self._runtime.forward("transcribe", [{"audio": encoded.getvalue()}])
        if isinstance(result, Exception):
            raise result
        return result["text"]

    def cancel(self) -> None:
        pass


class _WhisperRecording:
    def __init__(self, engine: Any) -> None:
        self._engine = engine
        self._session: Any = None

    def add(self, pcm: bytes) -> None:
        if self._session is None:
            self._session = self._engine.start_streaming()
        self._session.send_audio(pcm)

    def finish(self, sample_rate: int, pcm: bytes) -> str:
        if sample_rate != STREAM_SAMPLE_RATE:
            raise ValueError(
                f"Whisper needs {STREAM_SAMPLE_RATE} Hz audio, got {sample_rate} Hz"
            )
        if self._session is None:
            return self._engine._transcribe_pcm_text(pcm)
        self._session.send_audio(pcm)
        return self._session.finish()

    def cancel(self) -> None:
        if self._session is not None:
            self._session.cancel()


def _load_engine(backend: str, *, cpu: bool) -> Any:
    config = DictationConfig(backend=backend, cpu=cpu)  # type: ignore[arg-type]
    if backend == "whisper":
        from local_ai_dictation import whisper

        return whisper.load_engine(config)

    from local_ai_dictation import model

    model.kestrel_model_spec(backend)
    if backend == "parakeet":
        # Without CUDA model.load_engine would load transcribe.cpp in here; the
        # Blood app runs that itself (lad.tcpp).
        cuda = (
            not cpu
            and nvidia_driver_loaded()
            and model._load_runtime_dependencies()[2].cuda.is_available()
        )
        if not cuda:
            raise ModelError(
                CUDA_UNAVAILABLE, "Parakeet Ultra needs CUDA to run in the helper"
            )
    return model.load_engine(config)


def _warmup(backend: str, engine: Any) -> None:
    if backend == "whisper":
        from local_ai_dictation.whisper import warmup
    else:
        from local_ai_dictation.model import warmup
    warmup(engine)


def _cuda_status() -> dict[str, Any]:
    """Return what doctor.py reports about CUDA. Not imported from there: the Blood
    app replaces that module and the audio libraries it needs."""
    detail = "CUDA runtime is unavailable; CPU fallback remains usable"
    try:
        import torch

        if nvidia_driver_loaded() and torch.cuda.is_available():
            name = None
            with contextlib.suppress(Exception):
                name = str(torch.cuda.get_device_name(0))
            return {"available": True, "device_name": name}
    except ModuleNotFoundError:
        detail = "torch is not installed"
    except Exception as exc:
        detail = str(exc)
    return {"available": False, "device_name": None, "detail": detail}


def _check(backend: str) -> dict[str, Any]:
    """Tell the doctor what only Python can: whether the libraries import, and CUDA."""
    if backend == "whisper":
        from local_ai_dictation import whisper

        import_error = whisper.check_model_cache()["import_error"]
    else:
        from local_ai_dictation import model

        model.kestrel_model_spec(backend)
        _, import_error = model._check_import_readiness()
    return {"ok": True, "import_error": import_error, "cuda": _cuda_status()}


def _failure_kind(error: BaseException | None) -> str:
    """Tell why it failed from the error and its causes.

    The names stand for torch.OutOfMemoryError and huggingface_hub's
    LocalEntryNotFoundError, so this works whichever of the two is installed.
    """
    while error is not None:
        names = {cls.__name__ for cls in type(error).__mro__}
        if names & {"MemoryError", "OutOfMemoryError"} or (
            "out of memory" in str(error).lower()
        ):
            return "out_of_memory"
        if "LocalEntryNotFoundError" in names:
            return "model_missing"
        error = error.__cause__ or error.__context__
    return "failed"


def _failure(error: Exception, default_code: str) -> dict[str, Any]:
    coded = isinstance(error, ModelError)
    return {
        "ok": False,
        "code": error.code if coded else default_code,
        "kind": _failure_kind(error),
        "message": error.message if coded else str(error) or type(error).__name__,
    }


def _read_requests(requests: BinaryIO, inbox: queue.SimpleQueue) -> None:
    while True:
        header = requests.read(_REQUEST_HEADER.size)
        if len(header) == _REQUEST_HEADER.size:
            size, operation = _REQUEST_HEADER.unpack(header)
            payload = requests.read(size)
            if len(payload) == size:
                inbox.put((operation, payload))
                continue
        # The app closed the pipe or is gone. Leave at once, also in the middle
        # of a load or an inference: the kernel frees all memory of this process.
        os._exit(0)


def serve(requests: BinaryIO, replies: BinaryIO) -> None:
    inbox: queue.SimpleQueue = queue.SimpleQueue()
    threading.Thread(target=_read_requests, args=(requests, inbox), daemon=True).start()

    def reply(fields: dict[str, Any]) -> None:
        body = json.dumps(fields).encode()
        replies.write(_REPLY_HEADER.pack(len(body)) + body)
        replies.flush()

    backend = ""
    engine: Any = None
    recording: Any = None
    while True:
        operation, payload = inbox.get()
        if operation in (AUDIO, FINISH) and recording is None:
            recording = (
                _WhisperRecording(engine)
                if backend == "whisper"
                else _KestrelRecording(engine)
            )
        if operation == LOAD:
            try:
                options = json.loads(payload)
                backend = options["backend"]
                engine = _load_engine(backend, cpu=options["cpu"])
                reply({"ok": True, "device": engine._device})
            except Exception as exc:
                reply(_failure(exc, MODEL_IMPORT_FAILED))
        elif operation == WARMUP:
            try:
                _warmup(backend, engine)
                reply({"ok": True})
            except Exception as exc:
                reply(_failure(exc, MODEL_TRANSCRIBE_FAILED))
        elif operation == AUDIO:
            recording.add(payload)
        elif operation == FINISH:
            (sample_rate,) = _SAMPLE_RATE.unpack_from(payload)
            try:
                text = recording.finish(sample_rate, payload[_SAMPLE_RATE.size :])
                reply({"ok": True, "text": text})
            except Exception as exc:
                reply(_failure(exc, MODEL_TRANSCRIBE_FAILED))
            recording = None
        elif operation == CANCEL:
            if recording is not None:
                recording.cancel()
            recording = None
        elif operation == CHECK:
            try:
                reply(_check(json.loads(payload)["backend"]))
            except Exception as exc:
                reply(_failure(exc, MODEL_IMPORT_FAILED))
        else:
            raise ValueError(f"Unknown request: {operation}")


def main() -> None:
    # Keep the pipes private: whatever a library prints goes to stderr, and a
    # process that a library starts cannot hold them open.
    requests = os.fdopen(os.dup(0), "rb")
    replies = os.fdopen(os.dup(1), "wb")
    null = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null, 0)
    os.close(null)
    os.dup2(2, 1)
    # Only saves the app some waits, so a refusal (a per-user limit) is harmless.
    with contextlib.suppress(OSError):
        fcntl.fcntl(requests, fcntl.F_SETPIPE_SZ, _PIPE_BYTES)
    serve(requests, replies)


if __name__ == "__main__":
    main()
