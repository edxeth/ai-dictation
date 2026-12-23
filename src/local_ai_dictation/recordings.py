"""Captured dictation audio on disk, so a failed transcription never loses it."""

from __future__ import annotations

import audioop
import math
import os
import threading
import wave
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Mapping

from local_ai_dictation.audio import VAD_SAMPLE_RATE, Pcm16StreamConverter

KEPT_RECORDINGS = 20
_FULL_SCALE = 32768


def recordings_dir(env: Mapping[str, str] | None = None) -> Path:
    source = os.environ if env is None else env
    state_home = source.get("XDG_STATE_HOME") or Path.home() / ".local" / "state"
    return Path(state_home) / "local-ai-dictation" / "recordings"


def _dbfs(level: float) -> float:
    return 20 * math.log10(level / _FULL_SCALE) if level else -math.inf


class Recording:
    """The audio of one session, written to a private WAV while it is captured.

    The file is 16 kHz mono PCM16, which every backend reads. Each write also
    updates the WAV header, so the file stays readable when the process dies.
    A failed write is reported once and ends the saving, never the capture.
    """

    def __init__(self, directory: Path, report: Callable[[str], None]) -> None:
        self._directory = directory
        self._report = report
        # The capture thread writes; the session worker, a timed-out stop or
        # the shutdown closes.
        self._lock = threading.Lock()
        self._closed = False
        self._converter: Pcm16StreamConverter | None = None
        self._file: Any | None = None
        self._wav: wave.Wave_write | None = None
        self._path: Path | None = None
        self._saved_any = False
        self._save_error: OSError | None = None
        self._samples = 0
        self._square_sum = 0
        self._peak = 0
        # Transcription attempts made with this audio.
        self.attempts = 0

    def write(self, pcm: bytes, sample_rate: int) -> None:
        with self._lock:
            if self._closed:
                return
            if self._converter is None:
                self._converter = Pcm16StreamConverter(sample_rate, 1, VAD_SAMPLE_RATE)
            pcm = self._converter.convert(pcm)
            if not pcm:
                return
            samples = len(pcm) // 2
            self._samples += samples
            self._square_sum += audioop.rms(pcm, 2) ** 2 * samples
            self._peak = max(self._peak, audioop.max(pcm, 2))
            if self._save_error is not None:
                return
            try:
                if self._wav is None:
                    self._open()
                self._wav.writeframes(pcm)
                self._file.flush()
                self._saved_any = True
            except OSError as exc:
                self._save_error = exc
                self._close_file()
                if not self._saved_any and self._path is not None:
                    self._path.unlink(missing_ok=True)
                    self._path = None
        if self._save_error is not None:
            self._report(
                f"Could not save the recording in {self._directory}: "
                f"{self._save_error}. Dictation continues without the copy."
            )

    def _open(self) -> None:
        self._directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self._directory, 0o700)
        self._prune()
        name = datetime.now().strftime("dictation-%Y%m%d-%H%M%S-%f.wav")
        path = self._directory / name
        self._file = os.fdopen(
            os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb"
        )
        self._path = path
        self._wav = wave.open(self._file, "wb")
        self._wav.setnchannels(1)
        self._wav.setsampwidth(2)
        self._wav.setframerate(VAD_SAMPLE_RATE)

    def _close_file(self) -> None:
        for handle in (self._wav, self._file):
            if handle is None:
                continue
            try:
                handle.close()
            except OSError as exc:
                self._save_error = self._save_error or exc

    def _prune(self) -> None:
        """Delete the oldest kept recordings over the limit, never this one."""
        others = KEPT_RECORDINGS - (self._path is not None)
        try:
            kept = sorted(
                (
                    path
                    for path in self._directory.glob("dictation-*.wav")
                    if path != self._path
                ),
                key=lambda path: (path.stat().st_mtime_ns, path.name),
            )
            for path in kept[:-others]:
                path.unlink()
        except OSError as exc:
            self._report(f"Could not delete old recordings: {exc}")

    def close(self, *, keep: bool) -> bool:
        """Finish the file and keep or delete it. Only the first call counts."""
        with self._lock:
            if self._closed:
                return False
            self._closed = True
            self._close_file()
            if self._path is not None:
                if keep:
                    self._prune()
                else:
                    try:
                        self._path.unlink()
                    except OSError as exc:
                        self._report(f"Could not delete {self._path}: {exc}")
        return True

    def notice(self) -> str | None:
        """Tell the user where the captured audio is; None without audio."""
        if not self._samples:
            return None
        if self._path is None:
            return f"Recording not saved: {self._save_error}"
        if self._save_error is not None:
            return f"Recording partly kept: {self._path} ({self._save_error})"
        return f"Recording kept: {self._path}"

    def describe(self) -> str:
        """Length and level of the captured audio, for the log."""
        rms = math.sqrt(self._square_sum / self._samples) if self._samples else 0
        return (
            f"audio_s={self._samples / VAD_SAMPLE_RATE:.1f} "
            f"rms_dbfs={_dbfs(rms):.1f} peak_dbfs={_dbfs(self._peak):.1f}"
        )
