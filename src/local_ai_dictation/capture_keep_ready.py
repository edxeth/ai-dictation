"""Keep slow-resume microphones ready while the bridge runs.

WirePlumber 0.5.19 and later suspend an idle source after a timeout, and
waking it again delays the start of a recording. A source marked
`node.slow-resume` (see integrations/wireplumber) stays idle instead while a
connected PipeWire client sets `session.fast-capture-start`. Idle means the
device is open, but no stream runs and no audio is read.

The bridge keeps one such client connected: `pw-mon`, started with a
client configuration that sets the property. Without the WirePlumber rule,
or with an older WirePlumber, the client changes nothing.

Limit: WirePlumber holds a source only when it goes idle while the client is
connected. A source that is already suspended when the bridge starts still
wakes up once, on the first recording; after that it stays ready.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Mapping

KEEP_READY_CLIENT_CONF = """\
context.properties = {
    application.name = "AI Dictation (keep microphone ready)"
    session.fast-capture-start = true
}
context.spa-libs = {
    support.* = support/libspa-support
}
context.modules = [
    { name = libpipewire-module-protocol-native }
]
"""

# pw-mon exits when PipeWire stops; the client is started again after these
# delays, which grow while it keeps failing.
RESTART_DELAYS_S = (1.0, 2.0, 5.0, 15.0, 60.0)
# A client that ran this long counts as healthy; the delays start over.
HEALTHY_RUN_S = 30.0


def _keep_ready_command(pw_mon: str, setpriv: str) -> list[str]:
    # The kernel stops the client when the bridge dies, also on SIGKILL, so
    # no client keeps the microphone open without a bridge. The parent-death
    # signal follows the thread that starts the client: the supervisor
    # thread, which lives as long as the client.
    return [
        setpriv,
        "--pdeathsig",
        "TERM",
        "--",
        pw_mon,
        "--hide-props",
        "--hide-params",
        "--no-colors",
    ]


class CaptureKeepReady:
    """Owns the keep-ready PipeWire client for the lifetime of the bridge."""

    def __init__(
        self,
        command: list[str],
        env: dict[str, str],
        *,
        popen: Callable[..., subprocess.Popen[bytes]] = subprocess.Popen,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._command = command
        self._env = env
        self._popen = popen
        self._clock = clock or time.monotonic
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._process: subprocess.Popen[bytes] | None = None
        self._thread = threading.Thread(target=self._supervise, daemon=True)

    @classmethod
    def start(
        cls,
        env: Mapping[str, str] | None = None,
        **kwargs,
    ) -> "CaptureKeepReady | None":
        """Start the client, or return None when the system cannot run it.

        The client only shortens the start of a recording, so a failure to
        set it up is reported and the bridge runs without it.
        """
        source_env = dict(os.environ if env is None else env)
        pw_mon = shutil.which("pw-mon")
        # Without setpriv the client could outlive a crashed bridge and keep
        # the microphone open, so it is not started at all.
        setpriv = shutil.which("setpriv")
        runtime_dir = source_env.get("XDG_RUNTIME_DIR")
        if pw_mon is None or setpriv is None or not runtime_dir:
            return None
        config_path = (
            Path(runtime_dir) / "local-ai-dictation" / "keep-ready-client.conf"
        )
        try:
            config_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            config_path.write_text(KEEP_READY_CLIENT_CONF, encoding="utf-8")
        except OSError as exc:
            print(
                f"Keep-ready microphone client disabled: cannot write {config_path}: {exc}",
                file=sys.stderr,
            )
            return None
        keeper = cls(
            _keep_ready_command(pw_mon, setpriv),
            {**source_env, "PIPEWIRE_CONFIG_NAME": str(config_path)},
            **kwargs,
        )
        keeper._thread.start()
        return keeper

    def stop(self) -> None:
        self._stop.set()
        with self._lock:
            process = self._process
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=2)
        self._thread.join(timeout=5)

    def _supervise(self) -> None:
        failures = 0
        while not self._stop.is_set():
            started = self._clock()
            try:
                with self._lock:
                    if self._stop.is_set():
                        return
                    self._process = self._popen(
                        self._command,
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        env=self._env,
                    )
                status = self._process.wait()
                message = f"exited with status {status}"
            except OSError as exc:
                message = f"failed to start: {exc}"
            if self._stop.is_set():
                return
            failures = 0 if self._clock() - started >= HEALTHY_RUN_S else failures + 1
            delay = RESTART_DELAYS_S[min(failures, len(RESTART_DELAYS_S) - 1)]
            print(
                f"Keep-ready microphone client {message}; restarting in {delay:g} s",
                file=sys.stderr,
            )
            self._stop.wait(delay)
