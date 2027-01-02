"""Parakeet Ultra on transcribe.cpp, used where Kestrel would run on the CPU.

On a Ryzen 7 5800H laptop, Kestrel's CPU path took 1.0 s median and 5.6 s p95
on short dictation clips. transcribe.cpp took 0.26 s / 0.37 s on the Radeon
iGPU over Vulkan (Q8_0) and 0.34 s / 0.71 s on eight CPU threads (F16), and
never opened an NVIDIA device. F16 matched Kestrel's word error rate; Q8_0
differed by one word in each of two long clips. The measurements are on
branch prototype/transcribe-cpp-bench. Kestrel stays faster on CUDA, so this
runtime only replaces the CPU fallback.

The Cohere Transcribe models (cohere.py) share this module's runtime setup.
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
import os
import threading
import wave
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

from local_ai_dictation.audio import downmix_pcm16_to_mono, resample_pcm16_mono
from local_ai_dictation.errors import MODEL_IMPORT_FAILED, ModelError
from local_ai_dictation.gpu import nvidia_driver_loaded
from local_ai_dictation.types import TranscriptionResult

GGUF_REPO_ID = "handy-computer/parakeet-ultra-gguf"
# Third-party weights are pinned, as for the Bark checkpoints. This is the
# revision Hex ships and the one the benchmark measured.
GGUF_REVISION = "a1539be1b849ea7463b88343e5277b373d0c4ea9"
IGPU_MODEL_FILE = "parakeet-ultra-Q8_0.gguf"
CPU_MODEL_FILE = "parakeet-ultra-F16.gguf"
# Mesa's Vulkan driver for AMD GPUs (Arch package vulkan-radeon).
RADV_DRIVER_FILE = Path("/usr/share/vulkan/icd.d/radeon_icd.json")
# NVIDIA's proprietary Vulkan driver, used only by the Cohere models (cohere.py).
NVIDIA_DRIVER_FILE = Path("/usr/share/vulkan/icd.d/nvidia_icd.json")
# Eight threads were three times faster than sixteen on the 8-core 5800H.
CPU_THREADS = 8
MODEL_SAMPLE_RATE = 16000
_LOGGER = logging.getLogger(__name__)
_PCM16_FULL_SCALE = 32768.0


def _import_transcribe_cpp() -> Any:
    return importlib.import_module("transcribe_cpp")


def _hf_hub_download(
    repo_id: str, filename: str, *, revision: str, local_files_only: bool = False
) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(
        repo_id, filename, revision=revision, local_files_only=local_files_only
    )


def backend_environment(
    radv_driver_file: Path, nvidia_driver_file: Path | None = None
) -> dict[str, str]:
    """Return the settings that decide which GPUs transcribe.cpp can see.

    transcribe.cpp registers its backends, and the Vulkan loader reads its
    driver list, once per process when the library loads. Listing only RADV
    means the NVIDIA driver is never loaded, so a suspended dGPU is never
    enumerated. The NVIDIA driver is listed only when the caller passes it,
    which callers do only when its kernel module is already loaded. Without
    any Vulkan driver only the CPU backend may register.
    """
    drivers = [
        str(path)
        for path in (radv_driver_file, nvidia_driver_file)
        if path is not None and path.is_file()
    ]
    if drivers:
        return {
            "TRANSCRIBE_BACKENDS": "vulkan",
            "VK_DRIVER_FILES": os.pathsep.join(drivers),
        }
    return {"TRANSCRIBE_BACKENDS": "cpu"}


@contextmanager
def _scoped_environment(values: Mapping[str, str]) -> Iterator[None]:
    # The bridge starts other programs; they must not inherit the restriction.
    previous = {key: os.environ.get(key) for key in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@dataclass(frozen=True)
class RuntimeDevices:
    """The transcribe.cpp devices one engine may choose from.

    ``nvidia`` is set only when the caller allowed the dGPU and its driver is
    loaded now; the library may still list it from an earlier load.
    """

    nvidia: Any | None
    radeon: Any | None
    cpu: Any | None


def _vulkan_device(devices: Sequence[Any], vendor: str) -> Any | None:
    # Pick by vendor, never by position: with both drivers listed the order is
    # the loader's, and Ultra must stay on the Radeon.
    return next(
        (
            device
            for device in devices
            if device.kind == "vulkan" and vendor in device.description.upper()
        ),
        None,
    )


@contextmanager
def open_runtime(
    *, cpu: bool, allow_vulkan: bool = True
) -> Iterator[tuple[Any, RuntimeDevices]]:
    """Import transcribe.cpp with the backend environment and list its devices.

    ``cpu`` is the user's choice to keep off the NVIDIA GPU. The environment
    takes effect only at the first import in a process, so a process whose
    first load excluded the NVIDIA driver never sees the dGPU; callers fall
    back to the Radeon then. A CPU-only process such as Willow sets
    allow_vulkan=False to skip GPU discovery entirely.
    """
    allow_nvidia = allow_vulkan and not cpu and nvidia_driver_loaded()
    environment = (
        backend_environment(
            RADV_DRIVER_FILE, NVIDIA_DRIVER_FILE if allow_nvidia else None
        )
        if allow_vulkan
        else {"TRANSCRIBE_BACKENDS": "cpu"}
    )
    with _scoped_environment(environment):
        transcribe_cpp = _import_transcribe_cpp()
        devices = transcribe_cpp.backends()
        yield (
            transcribe_cpp,
            RuntimeDevices(
                nvidia=_vulkan_device(devices, "NVIDIA") if allow_nvidia else None,
                radeon=_vulkan_device(devices, "RADV"),
                cpu=next((d for d in devices if d.kind == "cpu"), None),
            ),
        )


def cpu_device(devices: RuntimeDevices) -> Any:
    if devices.cpu is None:
        raise RuntimeError("transcribe.cpp reported no CPU device")
    return devices.cpu


def resolve_model_file(repo_id: str, filename: str, revision: str) -> str:
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        return _hf_hub_download(
            repo_id, filename, revision=revision, local_files_only=True
        )
    except LocalEntryNotFoundError:
        return _hf_hub_download(repo_id, filename, revision=revision)


def cached_model_file(repo_id: str, filename: str, revision: str) -> str | None:
    """Return the cached path of a model file, or None; never downloads."""
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        return _hf_hub_download(
            repo_id, filename, revision=revision, local_files_only=True
        )
    except LocalEntryNotFoundError:
        return None


def library_installed() -> bool:
    return importlib.util.find_spec("transcribe_cpp") is not None


def check_model_cache() -> dict[str, Any]:
    """Report the planned device and its cached file without loading the library.

    Loading transcribe.cpp enumerates GPUs, so this reads only the RADV driver
    file, the Hugging Face cache, and the installed package metadata.
    """
    igpu = "VK_DRIVER_FILES" in backend_environment(RADV_DRIVER_FILE)
    filename = IGPU_MODEL_FILE if igpu else CPU_MODEL_FILE
    cache_path = cached_model_file(GGUF_REPO_ID, filename, GGUF_REVISION)
    return {
        "runtime": "transcribe.cpp",
        "device": "igpu" if igpu else "cpu",
        "model_id": GGUF_REPO_ID,
        "revision": GGUF_REVISION,
        "file": filename,
        "cache_present": cache_path is not None,
        "cache_path": cache_path,
        "import_ready": library_installed(),
    }


def read_model_pcm(path: str | Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wav_file:
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        sample_rate = wav_file.getframerate()
        frames = wav_file.readframes(wav_file.getnframes())
    if sample_width != 2:
        raise ValueError(
            f"transcribe.cpp input must be 16-bit PCM WAV: {path} has "
            f"{8 * sample_width}-bit samples"
        )
    mono = downmix_pcm16_to_mono(frames, channels)
    pcm16 = resample_pcm16_mono(mono, sample_rate, MODEL_SAMPLE_RATE)
    return np.frombuffer(pcm16, dtype="<i2").astype(np.float32) / _PCM16_FULL_SCALE


class GgufEngine:
    """One transcribe.cpp model and session, with fixed per-run options."""

    def __init__(
        self,
        model: Any,
        session: Any,
        *,
        device: str,
        run_options: Mapping[str, str] | None = None,
        truncated_error: type[BaseException] | None = None,
        result_metadata: Mapping[str, str] | None = None,
    ) -> None:
        self._model = model
        self._session = session
        self._device = device
        self._run_options = dict(run_options or {})
        # Added to every result, e.g. why the engine is not on its first device.
        self._result_metadata = dict(result_metadata or {})
        # transcribe_cpp.OutputTruncated; its partial text is kept.
        self._truncated_error = truncated_error
        # A transcribe.cpp session is not thread-safe; warmup and recording
        # run on separate threads.
        self._inference_lock = threading.Lock()

    def _run(self, pcm: np.ndarray, path: str) -> tuple[Any, str | None]:
        """Return the run result and, for a decode cut short, the reason."""
        try:
            return self._session.run(pcm, **self._run_options), None
        except Exception as exc:
            # A decode that hits the token budget, or that the library stops
            # for repeating itself, still carries the text decoded so far;
            # pasting it keeps the user's words instead of dropping them all.
            partial = getattr(exc, "partial_result", None)
            if (
                self._truncated_error is None
                or not isinstance(exc, self._truncated_error)
                or partial is None
            ):
                raise
            _LOGGER.warning(
                "transcribe.cpp stopped early on %s: %s; keeping the partial "
                "transcript",
                path,
                exc,
            )
            return partial, str(exc)

    def transcribe(self, audio: Sequence[str]) -> list[TranscriptionResult]:
        transcripts = []
        for path in audio:
            pcm = read_model_pcm(path)
            with self._inference_lock:
                result, truncated = self._run(pcm, path)
            # Normal dictation silences stderr during inference, so the cut
            # travels in the result for the caller to report.
            metadata = dict(self._result_metadata)
            if truncated is not None:
                metadata["truncated"] = truncated
            transcripts.append(
                TranscriptionResult(
                    text=result.text, device=self._device, metadata=metadata
                )
            )
        return transcripts

    def close(self) -> None:
        with self._inference_lock:
            self._session.close()
            self._model.close()


def load_engine(*, cpu: bool = True) -> GgufEngine:
    """Load Parakeet Ultra on the Radeon over Vulkan, else on eight CPU threads.

    Ultra never runs on the NVIDIA GPU here. ``cpu=False`` lets the first
    import in the process also list the NVIDIA driver (when its module is
    loaded), so a later Cohere load in the same process can use the dGPU.
    """
    try:
        with open_runtime(cpu=cpu) as (transcribe_cpp, devices):
            if devices.radeon is not None:
                model = transcribe_cpp.Model(
                    resolve_model_file(GGUF_REPO_ID, IGPU_MODEL_FILE, GGUF_REVISION),
                    device=devices.radeon,
                )
                return GgufEngine(model, model.session(), device="igpu")
            model = transcribe_cpp.Model(
                resolve_model_file(GGUF_REPO_ID, CPU_MODEL_FILE, GGUF_REVISION),
                device=cpu_device(devices),
            )
            return GgufEngine(model, model.session(n_threads=CPU_THREADS), device="cpu")
    except Exception as exc:
        raise ModelError(
            MODEL_IMPORT_FAILED,
            f"Could not load Parakeet Ultra on transcribe.cpp: {exc}",
        ) from exc
