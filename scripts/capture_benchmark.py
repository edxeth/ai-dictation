#!/usr/bin/env python3
"""Offline capture benchmark for record_audio_interruptible's pw-record path.

Runs real speech clips through the production subprocess capture path with a
fake pw-record that writes the clip as paced raw PCM, then a steady stream of
silence until SIGINT. No microphone, no network, no ASR: a fake parec and a
fake PyAudio make any fallback fail loudly instead of opening a real device.

Each source file is converted to 16 kHz mono PCM16 with ffmpeg and clipped to
its first and last loud frame. A private run directory under --out retains
the trimmed PCM and results. The simulated user presses stop 0, 100 or 300 ms
before the speech ends (stop_requested turns true at that moment).

Metrics per run:
  ready_to_first_chunk_ms  "Recording..." printed -> first on_audio_chunk
  ready_to_capture_ms      "Recording..." printed -> fake starts capturing
  head_lost_ms             clip samples missing at the start of the stream
  tail_lost_ms             clip samples missing at the end of the stream
  post_stop_kept_ms        audio kept after the stop press (negative: lost
                           before it)
  dropped_after_read_ms    audio the fake wrote that never reached the stream
  stop_latency_ms          stop press -> record_audio_interruptible returns
  stream_matches_return    streamed chunks equal the returned buffer

Usage:
  python scripts/capture_benchmark.py --sources DIR --out DIR [--runs N]
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from local_ai_dictation import dictation  # noqa: E402
from local_ai_dictation.types import DictationConfig  # noqa: E402

SAMPLE_RATE = 16000
FRAME_SAMPLES = SAMPLE_RATE // 100  # 10 ms
SPEECH_THRESHOLD_OF_PEAK = 0.05  # frame RMS relative to the loudest frame
SOURCE_SUFFIXES = {".wav", ".flac", ".mp3", ".ogg"}

FAKE_PW_RECORD = textwrap.dedent(
    '''\
    #!{python}
    """Fake pw-record: paced raw PCM from BENCH_CLIP, then silence until SIGINT."""
    import json, os, signal, sys, time

    events_path = os.environ["BENCH_EVENTS"]
    def event(name, **fields):
        with open(events_path, "a") as fh:
            fh.write(json.dumps({{"event": name, "t": time.monotonic(), **fields}}) + "\\n")

    args = sys.argv[1:]
    def opt(name):
        if name not in args:
            sys.exit(f"fake pw-record: missing {{name}} in {{args}}")
        return args[args.index(name) + 1]
    if "--raw" not in args or args[-1] != "-" or opt("--format") != "s16" or opt("--channels") != "1":
        sys.exit(f"fake pw-record: unsupported arguments {{args}}")
    rate = int(opt("--rate"))
    if rate != int(os.environ["BENCH_RATE"]):
        sys.exit(f"fake pw-record: rate {{rate}} != clip rate {{os.environ['BENCH_RATE']}}")
    latency = opt("--latency")
    if not latency.endswith("ms"):
        sys.exit(f"fake pw-record: unsupported --latency {{latency}}")
    chunk_bytes = 2 * rate * int(latency[:-2]) // 1000

    with open(os.environ["BENCH_CLIP"], "rb") as fh:
        clip = fh.read()
    stop = False
    def on_sigint(signum, frame):
        global stop
        stop = True
    signal.signal(signal.SIGINT, on_sigint)

    time.sleep(float(os.environ.get("BENCH_START_DELAY_MS", "0")) / 1000)
    out = sys.stdout.buffer
    t0 = time.monotonic()
    event("capture_start", t0=t0)
    written = 0
    index = 0
    try:
        while not stop:
            start = index * chunk_bytes
            data = clip[start:start + chunk_bytes]
            if len(data) < chunk_bytes:
                data += bytes(chunk_bytes - len(data))
            # A sample is available once its whole period has been captured.
            due = t0 + (start + chunk_bytes) / (2 * rate)
            delay = due - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            out.write(data)
            out.flush()
            written += len(data)
            index += 1
    except BrokenPipeError:
        event("broken_pipe", written=written)
        sys.exit(1)
    event("exit", written=written)
    '''
)

FAKE_PAREC = textwrap.dedent(
    """\
    #!/bin/sh
    echo '{"event": "parec_called"}' >> "$BENCH_EVENTS"
    exit 1
    """
)


class NoPyAudio:
    def __getattr__(self, name):
        raise RuntimeError(f"benchmark reached the PyAudio fallback ({name})")


class ReadyStream:
    def __init__(self) -> None:
        self.ready_at: float | None = None
        self.text: list[str] = []

    def write(self, text: str) -> int:
        if self.ready_at is None and "Recording" in text:
            self.ready_at = time.monotonic()
        self.text.append(text)
        return len(text)

    def flush(self) -> None:
        pass


def decode(path: Path) -> np.ndarray:
    pcm = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-ac",
            "1",
            "-ar",
            str(SAMPLE_RATE),
            "-f",
            "s16le",
            "-",
        ],
        check=True,
        capture_output=True,
    ).stdout
    return np.frombuffer(pcm, dtype=np.int16)


def speech_bounds(samples: np.ndarray) -> tuple[int, int]:
    frames = len(samples) // FRAME_SAMPLES
    if frames == 0:
        raise ValueError("source is shorter than one 10 ms frame")
    framed = samples[: frames * FRAME_SAMPLES].astype(np.float64).reshape(frames, -1)
    rms = np.sqrt((framed**2).mean(axis=1))
    if rms.max() == 0:
        raise ValueError("source is silent")
    loud = np.flatnonzero(rms >= rms.max() * SPEECH_THRESHOLD_OF_PEAK)
    first = int(loud[0]) * FRAME_SAMPLES
    last = (int(loud[-1]) + 1) * FRAME_SAMPLES
    # Start and end on a non-zero sample so a lost edge sample is visible.
    nonzero = np.flatnonzero(samples[first:last])
    return first + int(nonzero[0]), first + int(nonzero[-1]) + 1


def prepare_clips(sources: Path, out: Path) -> list[dict]:
    clips_dir = Path(tempfile.mkdtemp(prefix="clips-", dir=out))
    clips = []
    paths = sorted(p for p in sources.iterdir() if p.suffix.lower() in SOURCE_SUFFIXES)
    if not paths:
        raise SystemExit(f"no audio files ({sorted(SOURCE_SUFFIXES)}) in {sources}")
    for path in paths:
        samples = decode(path)
        first, last = speech_bounds(samples)
        clip = samples[first:last]
        with tempfile.NamedTemporaryFile(
            dir=clips_dir, suffix=".s16le", delete=False
        ) as raw:
            raw.write(clip.tobytes())
        clips.append(
            {
                "name": path.name,
                "source": str(path),
                "raw": raw.name,
                "trim_start_ms": first * 1000 / SAMPLE_RATE,
                "trim_end_ms": last * 1000 / SAMPLE_RATE,
                "samples": len(clip),
            }
        )
    return clips


def install_fakes(out: Path) -> Path:
    bin_dir = out / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    for name, body in (
        ("pw-record", FAKE_PW_RECORD.format(python=sys.executable)),
        ("parec", FAKE_PAREC),
    ):
        path = bin_dir / name
        path.write_text(body)
        path.chmod(0o755)
    os.environ["PATH"] = f"{bin_dir}{os.pathsep}{os.environ['PATH']}"
    return bin_dir


def read_events(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def ms(samples: int) -> float:
    return samples * 1000 / SAMPLE_RATE


def run_once(
    clip: dict, offset_ms: int, events_path: Path, start_delay_ms: int
) -> dict:
    events_path.unlink(missing_ok=True)
    os.environ.update(
        BENCH_CLIP=clip["raw"],
        BENCH_EVENTS=str(events_path),
        BENCH_RATE=str(SAMPLE_RATE),
        BENCH_START_DELAY_MS=str(start_delay_ms),
    )
    clip_pcm = np.fromfile(clip["raw"], dtype=np.int16)
    speech_seconds = len(clip_pcm) / SAMPLE_RATE
    chunks: list[tuple[float, bytes]] = []
    status = ReadyStream()
    state: dict = {"t0": None, "stop_at": None, "stopped_at": None}

    startup_deadline = time.monotonic() + start_delay_ms / 1000 + 5

    def stop_requested() -> bool:
        if state["stopped_at"] is not None:
            return True
        if state["t0"] is None:
            for event in read_events(events_path):
                if event["event"] == "capture_start":
                    state["t0"] = event["t0"]
                    state["stop_at"] = event["t0"] + speech_seconds - offset_ms / 1000
            if state["t0"] is None:
                if time.monotonic() > startup_deadline:
                    raise TimeoutError("Fake pw-record did not announce capture start")
                return False
        now = time.monotonic()
        if now >= state["stop_at"]:
            state["stopped_at"] = now
            return True
        return False

    returned = dictation.record_audio_interruptible(
        DictationConfig(),
        NoPyAudio(),
        SAMPLE_RATE,
        stop_requested=stop_requested,
        status_stream=status,
        on_audio_chunk=lambda data: chunks.append((time.monotonic(), data)),
    )
    returned_at = time.monotonic()
    events = read_events(events_path)
    if any(e["event"] in {"parec_called", "broken_pipe"} for e in events):
        raise RuntimeError(f"capture left the fake pw-record path: {events}")
    exit_events = [e for e in events if e["event"] == "exit"]
    if state["stopped_at"] is None or not exit_events:
        raise RuntimeError(
            f"run ended without a stop or fake exit: {events} {status.text}"
        )

    streamed = np.frombuffer(b"".join(data for _, data in chunks), dtype=np.int16)
    overlap = min(len(streamed), len(clip_pcm))
    mismatch = np.flatnonzero(streamed[:overlap] != clip_pcm[:overlap])
    tail = streamed[len(clip_pcm) :]
    written_samples = exit_events[-1]["written"] // 2
    t0 = state["t0"]
    stopped_at = state["stopped_at"]
    ready_at = status.ready_at
    return {
        "clip": clip["name"],
        "offset_ms": offset_ms,
        "speech_ms": ms(len(clip_pcm)),
        "streamed_ms": ms(len(streamed)),
        "prefix_exact": len(mismatch) == 0,
        "first_mismatch_ms": ms(int(mismatch[0])) if len(mismatch) else None,
        "trailing_is_silence": bool(not tail.any()),
        "head_lost_ms": 0.0 if len(mismatch) == 0 else None,
        "tail_lost_ms": ms(len(clip_pcm) - overlap) if len(mismatch) == 0 else None,
        "post_stop_kept_ms": (t0 + len(streamed) / SAMPLE_RATE - stopped_at) * 1000,
        "dropped_after_read_ms": ms(written_samples - len(streamed)),
        "ready_to_capture_ms": (t0 - ready_at) * 1000 if ready_at else None,
        "ready_to_first_chunk_ms": (chunks[0][0] - ready_at) * 1000
        if chunks and ready_at
        else None,
        "stop_to_last_chunk_ms": (chunks[-1][0] - stopped_at) * 1000
        if chunks
        else None,
        "stop_latency_ms": (returned_at - stopped_at) * 1000,
        "stream_matches_return": returned is not None
        and returned == streamed.tobytes(),
    }


SUMMARY_KEYS = (
    "tail_lost_ms",
    "post_stop_kept_ms",
    "dropped_after_read_ms",
    "ready_to_capture_ms",
    "ready_to_first_chunk_ms",
    "stop_latency_ms",
)


def summarize(results: list[dict]) -> str:
    header = ["clip", "stop before end", "runs", "exact", "match return"]
    header += [f"{key} med [min..max]" for key in SUMMARY_KEYS]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    groups: dict[tuple[str, int], list[dict]] = {}
    for row in results:
        groups.setdefault((row["clip"], row["offset_ms"]), []).append(row)
    for (clip, offset), rows in groups.items():
        cells = [
            clip,
            f"{offset} ms",
            str(len(rows)),
            f"{sum(r['prefix_exact'] and r['trailing_is_silence'] for r in rows)}/{len(rows)}",
            f"{sum(r['stream_matches_return'] for r in rows)}/{len(rows)}",
        ]
        for key in SUMMARY_KEYS:
            values = [r[key] for r in rows if r[key] is not None]
            if not values:
                cells.append("n/a")
                continue
            cells.append(
                f"{statistics.median(values):.0f} [{min(values):.0f}..{max(values):.0f}]"
            )
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--sources", type=Path, required=True, help="dir of speech audio"
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="dir for clips and results"
    )
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--offsets-ms", default="0,100,300")
    parser.add_argument(
        "--start-delay-ms", type=int, default=0, help="fake pw-record startup delay"
    )
    args = parser.parse_args()
    offsets = [int(value) for value in args.offsets_ms.split(",")]

    args.out.mkdir(parents=True, exist_ok=True)
    args.out = Path(tempfile.mkdtemp(prefix="capture-", dir=args.out))
    clips = prepare_clips(args.sources, args.out)
    install_fakes(args.out)
    commit = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "describe", "--always", "--dirty"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    results_path = args.out / f"results-{stamp}.jsonl"
    results = []
    for run in range(args.runs):
        for clip in clips:
            for offset in offsets:
                row = run_once(
                    clip, offset, args.out / "events.jsonl", args.start_delay_ms
                )
                row["run"] = run
                results.append(row)
                with results_path.open("a") as fh:
                    fh.write(json.dumps(row) + "\n")
                print(
                    f"run {run} {clip['name']} -{offset} ms: "
                    f"tail_lost={row['tail_lost_ms']} ms "
                    f"stop_latency={row['stop_latency_ms']:.0f} ms",
                    flush=True,
                )

    report = "\n".join(
        [
            f"# Capture benchmark {stamp}",
            "",
            f"- code: {REPO_ROOT} @ {commit}",
            f"- STOP_CAPTURE_DRAIN_SECONDS={dictation.STOP_CAPTURE_DRAIN_SECONDS} "
            f"PW_RECORD_LATENCY={dictation.PW_RECORD_LATENCY}",
            f"- fake start delay: {args.start_delay_ms} ms; runs: {args.runs}",
            f"- results: {results_path}",
            "",
            "## Clips",
            "",
            *(
                f"- {c['name']}: {ms(c['samples']):.0f} ms speech, "
                f"trimmed {c['trim_start_ms']:.0f}..{c['trim_end_ms']:.0f} ms of {c['source']}"
                for c in clips
            ),
            "",
            "## Results (ms; exact = streamed audio is the clip prefix + silence)",
            "",
            summarize(results),
            "",
        ]
    )
    summary_path = args.out / f"summary-{stamp}.md"
    summary_path.write_text(report)
    print(report)
    print(f"summary: {summary_path}")


if __name__ == "__main__":
    main()
