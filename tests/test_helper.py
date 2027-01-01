"""The PyTorch helper process, driven through its pipes with fake runtimes.

Only the model libraries are faked: ``main`` and ``model.load_engine`` are the
real ones. The protocol is documented in blood/pkg/pyhelper/README.md.
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
LOAD, WARMUP, TRANSCRIBE, CHECK = 1, 2, 4, 6

KESTREL = """
import io, types, wave
from local_ai_dictation import gguf, helper, model

class Runtime:
    def __init__(self, config):
        print("a library message on stdout", flush=True)

    def forward(self, task, inputs):
        audio = inputs[0]["audio"]
        with wave.open(io.BytesIO(audio) if isinstance(audio, bytes) else audio) as wav:
            pcm = wav.readframes(wav.getnframes())
            if pcm == b"ab":
                return [ValueError("invalid WAV")]
            return [{"text": f"{wav.getframerate()} {wav.getnchannels()} {pcm.hex()}"}]

cuda = types.SimpleNamespace(is_available=lambda: True)
torch = types.SimpleNamespace(cuda=cuda)
model._load_runtime_dependencies = lambda: (Runtime, types.SimpleNamespace, torch)
model._resolve_model_path = lambda spec: "/cached"
helper.nvidia_driver_loaded = model.nvidia_driver_loaded = lambda: True
"""


class Helper:
    def __init__(self, setup: str) -> None:
        self.process = subprocess.Popen(
            [sys.executable, "-c", setup + "\nhelper.main()\n"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env={**os.environ, "PYTHONPATH": str(SRC)},
        )

    def send(self, operation: int, payload: bytes = b"") -> None:
        self.process.stdin.write(struct.pack("<IB", len(payload), operation) + payload)
        self.process.stdin.flush()

    def reply(self) -> dict:
        (size,) = struct.unpack("<I", self.process.stdout.read(4))
        return json.loads(self.process.stdout.read(size))

    def load(self, backend: str, *, cpu: bool = False) -> dict:
        self.send(LOAD, json.dumps({"backend": backend, "cpu": cpu}).encode())
        return self.reply()

    def check(self, backend: str) -> dict:
        self.send(CHECK, json.dumps({"backend": backend}).encode())
        return self.reply()

    def transcribe(self, pcm: bytes, *, sample_rate: int = 16000) -> dict:
        self.send(TRANSCRIBE, struct.pack("<I", sample_rate) + pcm)
        return self.reply()


@pytest.fixture
def start_helper():
    helpers = []

    def start(setup: str) -> Helper:
        helpers.append(Helper(setup))
        return helpers[-1]

    yield start
    for helper in helpers:
        with helper.process:
            helper.process.kill()


def test_kestrel_backend_loads_warms_up_and_gets_the_audio_as_mono_pcm16_wav(
    start_helper,
):
    helper = start_helper(KESTREL)

    assert helper.load("bark-pro", cpu=True) == {"ok": True, "device": "cpu"}
    helper.send(WARMUP)
    assert helper.reply() == {"ok": True}
    assert helper.transcribe(b"\x01\x02\x03\x04", sample_rate=48000) == {
        "ok": True,
        "text": "48000 1 01020304",
    }


def test_transcription_error_keeps_its_code_and_the_helper(start_helper):
    helper = start_helper(KESTREL)
    helper.load("bark")

    assert helper.transcribe(b"ab") == {
        "ok": False,
        "code": "MODEL_TRANSCRIBE_FAILED",
        "kind": "failed",
        "message": "invalid WAV",
    }
    assert helper.transcribe(b"\x01\x01")["ok"] is True


@pytest.mark.parametrize(
    ("raises", "kind", "message"),
    [
        ("RuntimeError('weights cannot be loaded')", "failed", "weights cannot be"),
        ("type('OutOfMemoryError', (RuntimeError,), {})('x')", "out_of_memory", "x"),
        # CUDA libraries below PyTorch report it without a class of its own.
        ("RuntimeError('CUDA failed: out of memory')", "out_of_memory", "CUDA failed"),
        ("LocalEntryNotFoundError('offline')", "model_missing", "offline"),
    ],
)
def test_load_error_has_the_import_code_and_tells_its_cause(
    start_helper, raises, kind, message
):
    helper = start_helper(
        KESTREL
        + f"""
from huggingface_hub.errors import LocalEntryNotFoundError
def fail(spec):
    raise {raises}
model._resolve_model_path = fail
"""
    )

    reply = helper.load("bark-pro")

    assert (reply["ok"], reply["code"], reply["kind"]) == (
        False,
        "MODEL_IMPORT_FAILED",
        kind,
    )
    assert message in reply["message"]


# Requirement: the NVIDIA card stays untouched while its driver is not loaded, and
# Ultra without CUDA belongs to transcribe.cpp in the Blood app, not in here.
@pytest.mark.parametrize(
    ("setup", "cpu"),
    [
        (
            "helper.nvidia_driver_loaded = lambda: False\n"
            "def is_available(): raise AssertionError('touched CUDA')\n"
            "cuda.is_available = is_available\n",
            False,
        ),
        ("cuda.is_available = lambda: False\n", False),
        ("", True),
    ],
)
def test_ultra_without_cuda_is_refused_instead_of_loading_transcribe_cpp(
    start_helper, setup, cpu
):
    helper = start_helper(
        KESTREL + "gguf.load_engine = lambda: print('loaded transcribe.cpp')\n" + setup
    )

    assert helper.load("parakeet", cpu=cpu)["code"] == "CUDA_UNAVAILABLE"


def test_ultra_with_cuda_runs_on_kestrel(start_helper):
    assert start_helper(KESTREL).load("parakeet") == {"ok": True, "device": "cuda"}


def test_backend_that_needs_no_pytorch_is_refused(start_helper):
    reply = start_helper(KESTREL).load("cohere")

    assert reply["message"] == "Backend does not run on Kestrel: 'cohere'"


# Replaces the libraries that the check imports. ``None`` makes an import fail.
LIBRARIES = """
import sys, types
from local_ai_dictation import helper
cuda = types.SimpleNamespace(is_available=lambda: True, get_device_name=lambda i: "GPU")
sys.modules.update({
    "torch": types.SimpleNamespace(cuda=cuda),
    "kestrel": types.SimpleNamespace(),
    "kestrel.config": types.SimpleNamespace(RuntimeConfig=None),
    "kestrel.models": types.SimpleNamespace(),
    "kestrel.models.parakeet_tdt": types.SimpleNamespace(ParakeetTdtRuntime=None),
})
helper.nvidia_driver_loaded = lambda: True
"""


def test_check_reports_ready_libraries_and_the_cuda_device_without_a_load(
    start_helper,
):
    helper = start_helper(LIBRARIES)

    assert helper.check("parakeet") == {
        "ok": True,
        "import_error": None,
        "cuda": {"available": True, "device_name": "GPU"},
    }


def test_check_names_the_library_that_the_backend_cannot_import(start_helper):
    missing = "kestrel.models.parakeet_tdt"
    helper = start_helper(LIBRARIES + f"sys.modules[{missing!r}] = None\n")

    error = helper.check("bark")["import_error"]
    assert error.startswith("MODEL_IMPORT_FAILED: ")
    assert missing in error


# Requirement: an unloaded NVIDIA driver is never woken, also not by the check.
def test_check_does_not_touch_cuda_while_the_driver_is_not_loaded(start_helper):
    helper = start_helper(
        LIBRARIES
        + "helper.nvidia_driver_loaded = lambda: False\n"
        + "cuda.is_available = lambda: print('touched CUDA') or True\n"
    )

    assert helper.check("bark")["cuda"]["available"] is False
    helper.process.stdin.close()
    assert b"touched CUDA" not in helper.process.stderr.read()


def test_check_refuses_a_backend_that_needs_no_pytorch(start_helper):
    reply = start_helper(LIBRARIES).check("tstt")

    assert reply["message"] == "Backend does not run on Kestrel: 'tstt'"


def test_helper_exits_during_an_inference_when_the_app_goes_away(start_helper):
    helper = start_helper(
        KESTREL
        + """
import time
def hang(self, task, inputs):
    print("busy", flush=True)
    time.sleep(60)
Runtime.forward = hang
"""
    )
    helper.load("bark")
    helper.send(TRANSCRIBE, struct.pack("<I", 16000) + b"\x01\x01")
    # What a library prints on stdout arrives on stderr.
    assert helper.process.stderr.readline() == b"a library message on stdout\n"
    assert helper.process.stderr.readline() == b"busy\n"

    helper.process.stdin.close()

    assert helper.process.wait(timeout=10) == 0


def test_starting_the_helper_imports_no_model_library():
    code = (
        "import sys, local_ai_dictation.helper\n"
        "print({'torch', 'numpy', 'kestrel'} & set(sys.modules))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "PYTHONPATH": str(SRC)},
        capture_output=True,
        text=True,
        check=True,
    )

    assert result.stdout == "set()\n"
