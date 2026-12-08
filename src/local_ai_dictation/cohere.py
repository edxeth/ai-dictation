"""Cohere Transcribe 2 (2B) and Nano on transcribe.cpp.

On a Ryzen 7 5800H / RTX 3060 Laptop, short-clip median latency was 137 ms for
the 2B model (Q8_0) and 106 ms for Nano (Q8_0) on the NVIDIA GPU over Vulkan,
324 ms for Nano (Q8_0) and 693 ms for the 2B model (Q4_K_M) on the Radeon
iGPU. Word error rate was the same across these quantizations. The
measurements are on branch prototype/cohere-tstt-bench.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from local_ai_dictation import gguf
from local_ai_dictation.errors import MODEL_IMPORT_FAILED, ModelError

# English, as for Whisper; "clean" drops fillers and repetitions.
RUN_OPTIONS = {"language": "en", "transcript_style": "clean"}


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


def load_engine(model: CohereModel, *, cpu: bool) -> gguf.GgufEngine:
    """Load ``model`` on the NVIDIA GPU, else the Radeon, else eight CPU threads.

    ``cpu`` keeps the model off the NVIDIA GPU, as the app's ``cpu`` setting
    does. The NVIDIA GPU is used only over Vulkan and only when its kernel
    module is loaded.
    """
    try:
        with gguf.open_runtime(cpu=cpu) as (transcribe_cpp, devices):
            if devices.nvidia is not None:
                device, native_device = "dgpu", devices.nvidia
            elif devices.radeon is not None:
                device, native_device = "igpu", devices.radeon
            else:
                device, native_device = "cpu", gguf.cpu_device(devices)
            native_model = transcribe_cpp.Model(
                gguf.resolve_model_file(
                    model.repo_id, _model_file(model, device), model.revision
                ),
                device=native_device,
            )
            session = (
                native_model.session(n_threads=gguf.CPU_THREADS)
                if device == "cpu"
                else native_model.session()
            )
            return gguf.GgufEngine(
                native_model,
                session,
                device=device,
                run_options=RUN_OPTIONS,
                truncated_error=transcribe_cpp.OutputTruncated,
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
