"""Hold back only a possible quiet ending of Willow's live PCM stream."""

from __future__ import annotations

import hashlib
import logging
import tempfile
from collections import deque
from pathlib import Path
from typing import Any, Iterator
from urllib.request import build_opener

_LOG = logging.getLogger(__name__)
_REPO = "handy-computer/silero-vad-v6.2-gguf"
_REVISION = "a9b2d61c20ae4ddf3644edb34969e8185a485448"
_FILE = "silero-vad-v6.2-F32.gguf"
SILERO_SHA256 = "0d871a800c420fdd5d1b17a3aea4296d1c39608f0ff4a9295eb76457eb1c88e6"
# One Silero frame per Willow packet, 32 ms of 16 kHz mono PCM16.
PCM_PACKET_BYTES = 512 * 2
_BYTES_PER_MS = 32
_MAX_QUIET_PACKETS = 2000 * _BYTES_PER_MS // PCM_PACKET_BYTES
_MIN_QUIET_BYTES = 160 * _BYTES_PER_MS
_PAD_BYTES = 80 * _BYTES_PER_MS


def _verify(data: bytes) -> None:
    digest = hashlib.sha256(data).hexdigest()
    if digest != SILERO_SHA256:
        raise ValueError(f"Unexpected Silero model checksum: {digest}")


def _model_path() -> Path:
    """Share the pinned snapshot with Blood, without Hub or .netrc credentials."""
    from huggingface_hub import constants, hf_hub_url

    repo = "models--" + _REPO.replace("/", "--")
    path = Path(constants.HF_HUB_CACHE) / repo / "snapshots" / _REVISION / _FILE
    if path.is_file():
        _verify(path.read_bytes())
        return path
    if constants.HF_HUB_OFFLINE:
        raise FileNotFoundError(f"Offline and Silero is not cached at {path}")

    # The Hub's requests transport can read .netrc even with token=False.
    # A fresh stdlib opener has neither a credential store nor a cookie jar.
    url = hf_hub_url(_REPO, _FILE, revision=_REVISION)
    with build_opener().open(url, timeout=10) as response:
        data = response.read(1_241_056 + 1)
    _verify(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / _FILE
        staged.write_bytes(data)
        staged.replace(path)
    return path


def load_silero() -> Any:
    """The same CPU speech detector and pinned weights as Hex."""
    from local_ai_dictation import gguf

    path = str(_model_path())
    with gguf.open_runtime(cpu=True, allow_vulkan=False) as (runtime, devices):
        return runtime.Model(path, device=gguf.cpu_device(devices))


class SpeechTail:
    """A fresh detector stream per attempt. Never edit the saved recording."""

    def __init__(self) -> None:
        self._peak: float | None = None

    def packets(self, model: Any, source: Iterator[bytes]) -> Iterator[bytes]:
        if model is None:
            yield from source
            return
        import numpy as np

        try:
            detector = model.vad_session(n_threads=1)
        except Exception as exc:
            _LOG.warning("Cannot start Willow speech detection: %s", exc)
            yield from source
            return

        quiet: deque[bytes] = deque()
        quiet_bytes = 0
        try:
            for packet in source:
                try:
                    samples = (
                        np.frombuffer(packet, dtype="<i2").astype(np.float32) / 32768
                    )
                    result = detector.stream_feed(samples)
                    if len(packet) < PCM_PACKET_BYTES:
                        result = detector.stream_flush()
                    (probability,) = result.probs
                except Exception as exc:
                    _LOG.warning("Willow speech detection failed: %s", exc)
                    self._peak = None
                    yield from quiet
                    yield packet
                    yield from source
                    return
                self._peak = max(self._peak or 0.0, probability)
                # Require clear speech to start trimming. Even weak evidence
                # of a new word releases the entire pause in its original order.
                if self._peak < 0.5 or probability >= 0.15:
                    yield from quiet
                    quiet.clear()
                    quiet_bytes = 0
                    yield packet
                    continue
                quiet.append(packet)
                quiet_bytes += len(packet)
                if len(quiet) > _MAX_QUIET_PACKETS:
                    yield quiet.popleft()
        finally:
            detector.close()

        if quiet_bytes < _MIN_QUIET_BYTES:
            yield from quiet
            return
        # A long pause may have already sent more than the padding.
        sent = quiet_bytes - sum(map(len, quiet))
        for packet in quiet:
            if sent >= _PAD_BYTES:
                break
            yield packet[: _PAD_BYTES - sent]
            sent += len(packet)

    def invented_closing(self, text: str) -> bool:
        # Willow has no word timestamps. A silent tail alone is never
        # evidence against a phrase at the end of a longer transcript.
        return (
            self._peak is not None
            and self._peak < 0.15
            and text.rstrip(".!? \t\r\n").strip().lower() in {"thanks", "thank you"}
        )
