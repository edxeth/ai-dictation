"""Cohere Transcribe 2 (2B) and Nano on transcribe.cpp.

On a Ryzen 7 5800H / RTX 3060 Laptop, short-clip median latency was 137 ms for
the 2B model (Q8_0) and 106 ms for Nano (Q8_0) on the NVIDIA GPU over Vulkan,
324 ms for Nano (Q8_0) and 693 ms for the 2B model (Q4_K_M) on the Radeon
iGPU. Word error rate was the same across these quantizations. The
measurements are on branch prototype/cohere-tstt-bench.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from local_ai_dictation import gguf
from local_ai_dictation.errors import MODEL_IMPORT_FAILED, ModelError

# English, as for Whisper; "clean" drops fillers and repetitions.
RUN_OPTIONS = {"language": "en", "transcript_style": "clean"}
# Result metadata key and value when the NVIDIA GPU had too little free memory
# and the model runs on the Radeon or the CPU instead.
DEVICE_FALLBACK_KEY = "device_fallback"
NVIDIA_OUT_OF_MEMORY = "nvidia-out-of-memory"
_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class CohereModel:
    name: str
    repo_id: str
    # Third-party weights are pinned; these are the revisions the benchmark
    # measured.
    revision: str
    nvidia_file: str
    igpu_file: str
    cpu_file: str


COHERE_2B = CohereModel(
    name="Cohere Transcribe 2",
    repo_id="handy-computer/cohere-transcribe-2.0-gguf",
    revision="c5ee570b152bafdede71a08da15a10526d889209",
    nvidia_file="cohere-transcribe-2.0-Q8_0.gguf",
    # Q4_K_M was faster than Q8_0 off the NVIDIA GPU, at the same WER.
    igpu_file="cohere-transcribe-2.0-Q4_K_M.gguf",
    cpu_file="cohere-transcribe-2.0-Q4_K_M.gguf",
)
COHERE_NANO = CohereModel(
    name="Cohere Transcribe 2 Nano",
    repo_id="handy-computer/cohere-transcribe-2.0-nano-gguf",
    revision="e964315c3683c5c767418452ccce0819f455ac11",
    nvidia_file="cohere-transcribe-2.0-nano-Q8_0.gguf",
    igpu_file="cohere-transcribe-2.0-nano-Q8_0.gguf",
    cpu_file="cohere-transcribe-2.0-nano-Q8_0.gguf",
)
# Persisted backend keys (backend_state.COHERE_BACKENDS).
BACKEND_MODELS = {"cohere": COHERE_2B, "cohere-nano": COHERE_NANO}


def _model_file(model: CohereModel, device: str) -> str:
    return {
        "dgpu": model.nvidia_file,
        "igpu": model.igpu_file,
        "cpu": model.cpu_file,
    }[device]


def _open(
    transcribe_cpp: Any, model: CohereModel, device: str, native_device: Any
) -> tuple[Any, Any]:
    """Load ``model``'s file for ``device`` and open its session."""
    native_model = transcribe_cpp.Model(
        gguf.resolve_model_file(
            model.repo_id, _model_file(model, device), model.revision
        ),
        device=native_device,
    )
    try:
        session = (
            native_model.session(n_threads=gguf.CPU_THREADS)
            if device == "cpu"
            else native_model.session()
        )
    except BaseException:
        # Free the model's device memory before the caller tries elsewhere.
        native_model.close()
        raise
    return native_model, session


def _off_nvidia(devices: gguf.RuntimeDevices) -> tuple[str, Any]:
    if devices.radeon is not None:
        return "igpu", devices.radeon
    return "cpu", gguf.cpu_device(devices)


def load_engine(model: CohereModel, *, cpu: bool) -> gguf.GgufEngine:
    """Load ``model`` on the NVIDIA GPU, else the Radeon, else eight CPU threads.

    ``cpu`` keeps the model off the NVIDIA GPU, as the app's ``cpu`` setting
    does. The NVIDIA GPU is used only over Vulkan and only when its kernel
    module is loaded. When the NVIDIA GPU has too little free memory, the
    model loads on the Radeon (else the CPU) and every result carries
    ``DEVICE_FALLBACK_KEY``; any other load error fails.
    """
    try:
        with gguf.open_runtime(cpu=cpu) as (transcribe_cpp, devices):
            result_metadata: dict[str, str] = {}
            if devices.nvidia is None:
                device, native_device = _off_nvidia(devices)
                native_model, session = _open(
                    transcribe_cpp, model, device, native_device
                )
            else:
                try:
                    device = "dgpu"
                    native_model, session = _open(
                        transcribe_cpp, model, device, devices.nvidia
                    )
                except transcribe_cpp.OutOfMemory as exc:
                    # A failed load returns no handle to free; a failed session
                    # closed its model in _open. The process keeps the NVIDIA
                    # driver open; a backend switch restarts the bridge.
                    device, native_device = _off_nvidia(devices)
                    _LOGGER.warning(
                        "%s did not fit in the NVIDIA GPU's free memory (%s); "
                        "loading it on %s instead",
                        model.name,
                        exc,
                        device,
                    )
                    result_metadata[DEVICE_FALLBACK_KEY] = NVIDIA_OUT_OF_MEMORY
                    native_model, session = _open(
                        transcribe_cpp, model, device, native_device
                    )
            return gguf.GgufEngine(
                native_model,
                session,
                device=device,
                run_options=RUN_OPTIONS,
                truncated_error=transcribe_cpp.OutputTruncated,
                result_metadata=result_metadata,
            )
    except Exception as exc:
        raise ModelError(
            MODEL_IMPORT_FAILED,
            f"Could not load {model.name} on transcribe.cpp: {exc}",
        ) from exc


def _planned_device(*, cpu: bool) -> str:
    # Mirrors load_engine from files alone: importing transcribe.cpp would
    # enumerate GPUs and could wake the dGPU.
    if not cpu and gguf.nvidia_driver_loaded() and gguf.NVIDIA_DRIVER_FILE.is_file():
        return "dgpu"
    if gguf.RADV_DRIVER_FILE.is_file():
        return "igpu"
    return "cpu"


def check_model_cache(model: CohereModel, *, cpu: bool) -> dict[str, Any]:
    """Report the planned device and its cached file without loading the library."""
    device = _planned_device(cpu=cpu)
    filename = _model_file(model, device)
    cache_path = gguf.cached_model_file(model.repo_id, filename, model.revision)
    return {
        "runtime": "transcribe.cpp",
        "device": device,
        "model_id": model.repo_id,
        "revision": model.revision,
        "file": filename,
        "cache_present": cache_path is not None,
        "cache_path": cache_path,
        "import_ready": gguf.library_installed(),
    }
