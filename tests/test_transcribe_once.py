from __future__ import annotations

import io
import tempfile

import pytest

from local_ai_dictation import dictation
from local_ai_dictation.errors import MODEL_TRANSCRIBE_FAILED, ModelError
from local_ai_dictation.types import DictationConfig


class _FailingEngine:
    def transcribe(self, audio):
        raise RuntimeError("tstt did not finish in 25 seconds")


# F6: a failed inference must not leave the user's recording on disk.
def test_failed_inference_deletes_the_temporary_recording(monkeypatch, tmp_path):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(dictation, "spinner_animation", lambda *args, **kwargs: None)
    monkeypatch.setattr(dictation, "has_probable_speech", lambda *args, **kwargs: True)

    with pytest.raises(ModelError, match="25 seconds") as error:
        dictation._transcribe_once(
            DictationConfig(backend="tstt"),
            _FailingEngine(),
            b"\x11\x22" * 1600,
            16000,
            status_stream=io.StringIO(),
        )

    assert error.value.code == MODEL_TRANSCRIBE_FAILED
    assert list(tmp_path.iterdir()) == []
