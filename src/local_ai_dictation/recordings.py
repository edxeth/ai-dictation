"""Captured dictation audio in files, so a failed transcription never loses it."""

from __future__ import annotations

import audioop
import math
import os
import threading
import wave
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Mapping

from local_ai_dictation.audio import VAD_SAMPLE_RATE, Pcm16StreamConverter

# The newest recordings stay, this many in each group. A group of its own keeps
# successes, and noise that a backend answers with no text, from pushing out
# the recording of a real failure. The groups are subdirectories.
KEPT_RECORDINGS = 20
UNRESOLVED = "."
BLANK = "blank"
DELIVERED = "delivered"
# Audio that may wait in memory for a slow disk (32 kB per second).
MAX_UNSAVED_S = 60
# How long close() waits for the disk.
CLOSE_WAIT_S = 2.0
_FULL_SCALE = 32768


def recordings_dir(env: Mapping[str, str] | None = None) -> Path:
    """The user's folder for recordings, which may vanish at a reboot.

    Other users can write to the temporary directory too, so the folder has the
    user ID in its name, and saving fails when another user owns it.
    local-ai-dictation-toggle.sh names the same folder.
    """
    source = os.environ if env is None else env
    return Path(source.get("TMPDIR") or "/tmp") / f"local-ai-dictation-{os.getuid()}"


def _dbfs(level: float) -> float:
    return 20 * math.log10(level / _FULL_SCALE) if level else -math.inf


class Recording:
    """The audio of one session, written to a private WAV while it is captured.

    The file is 16 kHz mono PCM16, which every backend reads. Each write also
    updates the WAV header, so the file stays readable when the process dies.
    Until close() names another group, the file counts as unresolved.

    Only a thread of its own touches the disk, so write() never blocks and
    close() waits a bounded time. A failed or too slow disk is reported once
    and ends the saving, never the capture.
    """

    def __init__(self, directory: Path, report: Callable[[str], None]) -> None:
        self._directory = directory
        self._report = report
        # Guards the fields that the capture thread, the saving thread and the
        # closing thread share. Never held during a disk access or a report.
        self._changed = threading.Condition()
        self._unsaved = bytearray()
        self._closed = False
        self._group: str | None = UNRESOLVED
        self._save_error: str | None = None
        self._converter: Pcm16StreamConverter | None = None
        self._samples = 0
        self._square_sum = 0
        self._peak = 0
        # Set when the saving thread is done with the file.
        self._settled = threading.Event()
        self._path: Path | None = None
        # Transcription attempts made with this audio.
        self.attempts = 0

    def write(self, pcm: bytes, sample_rate: int) -> None:
        with self._changed:
            if self._closed:
                return
            if self._converter is None:
                self._converter = Pcm16StreamConverter(sample_rate, 1, VAD_SAMPLE_RATE)
            pcm = self._converter.convert(pcm)
            if not pcm:
                return
            if not self._samples:
                threading.Thread(target=self._save, daemon=True).start()
            samples = len(pcm) // 2
            self._samples += samples
            self._square_sum += audioop.rms(pcm, 2) ** 2 * samples
            self._peak = max(self._peak, audioop.max(pcm, 2))
            if self._save_error is not None:
                return
            too_slow = (
                len(self._unsaved) + len(pcm) > MAX_UNSAVED_S * VAD_SAMPLE_RATE * 2
            )
            if too_slow:
                self._save_error = "the disk is too slow"
            else:
                self._unsaved.extend(pcm)
                self._changed.notify_all()
        if too_slow:
            self._report_lost_saving()

    def _report_lost_saving(self) -> None:
        self._report(
            f"Could not save the recording in {self._directory}: "
            f"{self._save_error}. Dictation continues without the copy."
        )

    def _save(self) -> None:
        """Write the audio as it arrives, then file it; the saving thread."""
        try:
            saved_any = False
            try:
                with closing(self._open()) as file, wave.open(file, "wb") as wav:
                    wav.setnchannels(1)
                    wav.setsampwidth(2)
                    wav.setframerate(VAD_SAMPLE_RATE)
                    while pcm := self._next_unsaved():
                        wav.writeframes(pcm)
                        file.flush()
                        saved_any = True
            except OSError as exc:
                with self._changed:
                    self._save_error = self._save_error or str(exc)
                    self._unsaved.clear()
                self._report_lost_saving()
            if not saved_any and self._path is not None:
                self._path.unlink(missing_ok=True)
                self._path = None
            with self._changed:
                self._changed.wait_for(lambda: self._closed)
            if self._path is not None:
                self._file_away(self._path)
        except OSError as exc:
            self._report(f"Could not file the recording {self._path}: {exc}")
        finally:
            self._settled.set()

    def _open(self) -> Any:
        self._make_private(self._directory)
        self._prune(UNRESOLVED)
        name = datetime.now().strftime("dictation-%Y%m%d-%H%M%S-%f.wav")
        path = self._directory / name
        file = os.fdopen(
            os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb"
        )
        self._path = path
        return file

    def _next_unsaved(self) -> bytes:
        """Wait for audio; empty when the recording is closed and all is saved."""
        with self._changed:
            self._changed.wait_for(lambda: self._unsaved or self._closed)
            pcm = bytes(self._unsaved)
            self._unsaved.clear()
            return pcm

    def _file_away(self, path: Path) -> None:
        if self._group is None:
            path.unlink()
            return
        if self._group != UNRESOLVED:
            self._make_private(self._directory / self._group)
            self._path = path.rename(self._directory / self._group / path.name)
        self._prune(self._group)

    @staticmethod
    def _make_private(directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(directory, 0o700)

    def _prune(self, group: str) -> None:
        """Delete the oldest recordings of a group over its limit, never this one."""
        others = KEPT_RECORDINGS - (self._path is not None)
        try:
            kept = sorted(
                (
                    path
                    for path in (self._directory / group).glob("dictation-*.wav")
                    if path != self._path
                ),
                key=lambda path: (path.stat().st_mtime_ns, path.name),
            )
            for path in kept[:-others]:
                path.unlink()
        except OSError as exc:
            self._report(f"Could not delete old recordings: {exc}")

    def close(self, group: str | None) -> bool:
        """Finish the file and file it in the group; None deletes it.

        Only the first call counts; it returns True. When the disk does not
        finish in time, the saving thread completes the work later.
        """
        with self._changed:
            if self._closed:
                return False
            self._closed = True
            self._group = group
            self._changed.notify_all()
        if self._samples and not self._settled.wait(timeout=CLOSE_WAIT_S):
            with self._changed:
                self._save_error = self._save_error or "the disk did not finish in time"
        return True

    @property
    def saved(self) -> bool:
        """After close(): all the captured audio is in the file."""
        return self._save_error is None

    def notice(self) -> str | None:
        """After close(), tell the user where the audio is; None without audio."""
        if not self._samples:
            return None
        if not self._settled.is_set():
            return (
                f"Recording may be incomplete ({self._save_error}); "
                f"look in {self._directory}"
            )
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
