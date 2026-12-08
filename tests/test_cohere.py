from __future__ import annotations

import os
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_gguf import (
    NVIDIA,
    RADEON,
    FakeOutputTruncated,
    FakeTranscribeCpp,
    _device,
    _install,
    _nvidia_driver,
    _radv_driver,
)

from local_ai_dictation import cohere
from local_ai_dictation import gguf as gguf_module
from local_ai_dictation import model as model_module
from local_ai_dictation.errors import (
    MODEL_IMPORT_FAILED,
    MODEL_TRANSCRIBE_FAILED,
    ModelError,
)

PIN_2B = "c5ee570b152bafdede71a08da15a10526d889209"
PIN_NANO = "e964315c3683c5c767418452ccce0819f455ac11"


@pytest.fixture
def downloads(monkeypatch):
    requests: list[tuple[str, str, str, bool]] = []

    def hf_hub_download(repo_id, filename, *, revision, local_files_only=False):
        requests.append((repo_id, filename, revision, local_files_only))
        return f"/hf-cache/{filename}"

    monkeypatch.setattr(gguf_module, "_hf_hub_download", hf_hub_download)
    return requests


def _all_devices():
    # The order the Vulkan loader reported on the benchmark laptop.
    return [_device(*RADEON), _device(*NVIDIA), _device("cpu", "AMD Ryzen 7 5800H")]


def _speech_wav(tmp_path: Path) -> Path:
    path = tmp_path / "speech.wav"
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16000)
        wav_file.writeframes(b"\x00\x10" * 1600)
    return path


# Requirement: NVIDIA over Vulkan when its driver is loaded and cpu is off;
# the 2B model uses Q8_0 there; English, clean transcript.
def test_2b_runs_on_the_nvidia_gpu_with_q8_and_clean_english(
    monkeypatch, tmp_path, downloads
):
    radv = _radv_driver(tmp_path)
    nvidia = _nvidia_driver(tmp_path)
    fake = FakeTranscribeCpp(_all_devices())
    _install(
        monkeypatch, fake, radv_driver=radv, nvidia_driver=nvidia, nvidia_loaded=True
    )

    engine = cohere.load_engine(cohere.COHERE_2B, cpu=False)
    result = model_module.transcribe_wav(engine, _speech_wav(tmp_path))

    expected = {
        "TRANSCRIBE_BACKENDS": "vulkan",
        "VK_DRIVER_FILES": f"{radv}{os.pathsep}{nvidia}",
    }
    assert fake.environments == {
        "import": expected,
        "backends": expected,
        "model": expected,
    }
    assert "VK_DRIVER_FILES" not in os.environ
    (model,) = fake.models
    assert model.device.description == NVIDIA[1]
    assert model.path == Path("/hf-cache/cohere-transcribe-2.0-Q8_0.gguf")
    assert model.session_options == {}
    assert model.session_handle.run_options == [
        {"language": "en", "transcript_style": "clean"}
    ]
    assert result.text == "Run the focused tests."
    assert result.device == "dgpu"
    assert downloads == [
        (
            "handy-computer/cohere-transcribe-2.0-gguf",
            "cohere-transcribe-2.0-Q8_0.gguf",
            PIN_2B,
            True,
        )
    ]


# Requirement: the cpu setting keeps Cohere off the NVIDIA GPU; off NVIDIA the
# 2B model uses Q4_K_M.
def test_cpu_setting_puts_the_2b_model_on_the_radeon_with_q4(
    monkeypatch, tmp_path, downloads
):
    radv = _radv_driver(tmp_path)
    fake = FakeTranscribeCpp([_device(*RADEON), _device("cpu", "CPU")])
    _install(
        monkeypatch,
        fake,
        radv_driver=radv,
        nvidia_driver=_nvidia_driver(tmp_path),
        nvidia_loaded=True,
    )

    engine = cohere.load_engine(cohere.COHERE_2B, cpu=True)

    assert fake.environments["import"]["VK_DRIVER_FILES"] == str(radv)
    (model,) = fake.models
    assert model.device.description == RADEON[1]
    assert model.path == Path("/hf-cache/cohere-transcribe-2.0-Q4_K_M.gguf")
    assert engine._device == "igpu"


# An NVIDIA device listed by an earlier import in the process is not used once
# the driver is unloaded: that would wake or fail on a powered-off dGPU.
def test_nvidia_device_left_from_an_earlier_import_is_skipped_without_its_driver(
    monkeypatch, tmp_path, downloads
):
    fake = FakeTranscribeCpp(_all_devices())
    _install(
        monkeypatch,
        fake,
        radv_driver=_radv_driver(tmp_path),
        nvidia_driver=_nvidia_driver(tmp_path),
        nvidia_loaded=False,
    )

    engine = cohere.load_engine(cohere.COHERE_NANO, cpu=False)

    assert fake.models[0].device.description == RADEON[1]
    assert fake.models[0].path == Path("/hf-cache/cohere-transcribe-2.0-nano-Q8_0.gguf")
    assert engine._device == "igpu"
    assert downloads[0][2] == PIN_NANO


# A process whose first import excluded the NVIDIA driver lists no NVIDIA
# device; Cohere falls back to the Radeon instead of failing.
def test_nvidia_allowed_but_not_listed_falls_back_to_the_radeon(
    monkeypatch, tmp_path, downloads
):
    fake = FakeTranscribeCpp([_device(*RADEON), _device("cpu", "CPU")])
    _install(
        monkeypatch,
        fake,
        radv_driver=_radv_driver(tmp_path),
        nvidia_driver=_nvidia_driver(tmp_path),
        nvidia_loaded=True,
    )

    engine = cohere.load_engine(cohere.COHERE_NANO, cpu=False)

    assert fake.models[0].device.description == RADEON[1]
    assert engine._device == "igpu"


# Requirement: without a usable GPU, eight CPU threads.
def test_without_vulkan_drivers_cohere_runs_on_eight_cpu_threads(
    monkeypatch, downloads
):
    fake = FakeTranscribeCpp([_device("cpu", "AMD Ryzen 7 5800H")])
    _install(monkeypatch, fake, radv_driver=None, nvidia_loaded=True)

    engine = cohere.load_engine(cohere.COHERE_2B, cpu=False)

    assert fake.environments["import"] == {
        "TRANSCRIBE_BACKENDS": "cpu",
        "VK_DRIVER_FILES": None,
    }
    (model,) = fake.models
    assert model.device.kind == "cpu"
    assert model.path == Path("/hf-cache/cohere-transcribe-2.0-Q4_K_M.gguf")
    assert model.session_options == {"n_threads": 8}
    assert engine._device == "cpu"


def test_cohere_load_errors_keep_the_model_error_contract(monkeypatch, downloads):
    fake = FakeTranscribeCpp(
        [_device("cpu", "CPU")], fail_load=RuntimeError("bad GGUF header")
    )
    _install(monkeypatch, fake, radv_driver=None)

    with pytest.raises(ModelError, match="Nano.*bad GGUF header") as error:
        cohere.load_engine(cohere.COHERE_NANO, cpu=True)

    assert error.value.code == MODEL_IMPORT_FAILED
    assert "TRANSCRIBE_BACKENDS" not in os.environ


def _loaded_cpu_engine(monkeypatch):
    fake = FakeTranscribeCpp([_device("cpu", "CPU")])
    _install(monkeypatch, fake, radv_driver=None)
    monkeypatch.setattr(
        gguf_module,
        "_hf_hub_download",
        lambda repo_id, filename, *, revision, local_files_only=False: filename,
    )
    return cohere.load_engine(cohere.COHERE_NANO, cpu=True), fake


# Decision: a decode stopped at the token cap or for repetition keeps the text
# decoded so far, so the user's words are not lost.
def test_truncated_decode_returns_the_partial_transcript(monkeypatch, tmp_path):
    engine, fake = _loaded_cpu_engine(monkeypatch)
    fake.models[0].session_handle.fail_run = FakeOutputTruncated(
        "output truncated (status 18)", "The words before the loop"
    )

    result = model_module.transcribe_wav(engine, _speech_wav(tmp_path))

    assert result.text == "The words before the loop"


def test_truncated_decode_without_partial_text_fails_the_transcription(
    monkeypatch, tmp_path
):
    engine, fake = _loaded_cpu_engine(monkeypatch)
    fake.models[0].session_handle.fail_run = FakeOutputTruncated("truncated", None)

    with pytest.raises(ModelError, match="truncated") as error:
        model_module.transcribe_wav(engine, _speech_wav(tmp_path))

    assert error.value.code == MODEL_TRANSCRIBE_FAILED


class FakeAborted(RuntimeError):
    """Mirrors transcribe_cpp.Aborted, which also carries a partial result."""

    partial_result = SimpleNamespace(text="half a sentence")


# Only a truncated decode keeps partial text; other errors, even ones that
# carry a partial result, fail the transcription.
def test_other_run_errors_fail_the_transcription(monkeypatch, tmp_path):
    engine, fake = _loaded_cpu_engine(monkeypatch)
    fake.models[0].session_handle.fail_run = FakeAborted("run aborted (status 13)")

    with pytest.raises(ModelError, match="run aborted") as error:
        model_module.transcribe_wav(engine, _speech_wav(tmp_path))

    assert error.value.code == MODEL_TRANSCRIBE_FAILED


def _cache_lookup(cached: set[str]):
    from huggingface_hub.errors import LocalEntryNotFoundError

    def hf_hub_download(repo_id, filename, *, revision, local_files_only=False):
        assert local_files_only, "the cache check must never download"
        if filename not in cached:
            raise LocalEntryNotFoundError(f"{filename} is not cached")
        return f"/hf-cache/{revision}/{filename}"

    return hf_hub_download


def _forbid_library_import(monkeypatch):
    # Importing transcribe_cpp enumerates GPUs, which can wake a suspended dGPU.
    def forbidden():
        raise AssertionError("the cache check must not import transcribe_cpp")

    monkeypatch.setattr(gguf_module, "_import_transcribe_cpp", forbidden)


def test_cache_check_plans_the_nvidia_file_without_loading_the_library(
    monkeypatch, tmp_path
):
    _forbid_library_import(monkeypatch)
    monkeypatch.setattr(gguf_module, "RADV_DRIVER_FILE", _radv_driver(tmp_path))
    monkeypatch.setattr(gguf_module, "NVIDIA_DRIVER_FILE", _nvidia_driver(tmp_path))
    monkeypatch.setattr(gguf_module, "nvidia_driver_loaded", lambda: True)
    monkeypatch.setattr(
        gguf_module,
        "_hf_hub_download",
        _cache_lookup({"cohere-transcribe-2.0-Q8_0.gguf"}),
    )
    monkeypatch.setattr(gguf_module, "library_installed", lambda: True)

    assert cohere.check_model_cache(cohere.COHERE_2B, cpu=False) == {
        "runtime": "transcribe.cpp",
        "device": "dgpu",
        "model_id": "handy-computer/cohere-transcribe-2.0-gguf",
        "revision": PIN_2B,
        "file": "cohere-transcribe-2.0-Q8_0.gguf",
        "cache_present": True,
        "cache_path": f"/hf-cache/{PIN_2B}/cohere-transcribe-2.0-Q8_0.gguf",
        "import_ready": True,
    }
    # The cpu setting plans the Radeon file, which is not cached here.
    off_nvidia = cohere.check_model_cache(cohere.COHERE_2B, cpu=True)
    assert off_nvidia["device"] == "igpu"
    assert off_nvidia["file"] == "cohere-transcribe-2.0-Q4_K_M.gguf"
    assert off_nvidia["cache_present"] is False
    assert off_nvidia["cache_path"] is None


def test_cache_check_plans_the_cpu_without_any_vulkan_driver(monkeypatch):
    _forbid_library_import(monkeypatch)
    monkeypatch.setattr(gguf_module, "RADV_DRIVER_FILE", Path("/missing/radeon.json"))
    monkeypatch.setattr(gguf_module, "NVIDIA_DRIVER_FILE", Path("/missing/nv.json"))
    monkeypatch.setattr(gguf_module, "nvidia_driver_loaded", lambda: True)
    monkeypatch.setattr(gguf_module, "_hf_hub_download", _cache_lookup(set()))
    monkeypatch.setattr(gguf_module, "library_installed", lambda: False)

    status = cohere.check_model_cache(cohere.COHERE_NANO, cpu=False)

    assert status["device"] == "cpu"
    assert status["file"] == "cohere-transcribe-2.0-nano-Q8_0.gguf"
    assert status["import_ready"] is False
