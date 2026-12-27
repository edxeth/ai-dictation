# Blood port: architecture

The Python app in `src/` is being ported to [Blood](https://github.com/anomalyco/blood) in this folder, package by package. Python stays untouched and releasable until the Blood app passes the same behavior checks. Python source and its tests are the behavior reference.

## Decisions (made by the user, 2026-12-27)

- Backends that need PyTorch (Whisper, and the Kestrel backends Parakeet Ultra on CUDA, Parakeet Redux, Bark 3.0, Bark 3.0 Pro) stay available through a small Python helper process. The Blood app owns everything else.
- The desktop window is rewritten in Blood UI. The Electrobun app is replaced.
- The Blood code lives here, beside Python, on branch `blood-migration`.
- Target platforms are Linux and macOS. Windows and WSL are out of scope: their fallbacks and the Windows packaging commands are not ported. Platform-specific code sits behind one small seam per package (capture, clipboard and paste, GPU selection), so the macOS side can be added and tested on a Mac. Nothing for macOS can be built or tested on the Linux development machine.
- Latency of recording and transcribing is the top priority after correct behavior.

## Goals, in order

1. Same observable behavior as v1.6.0 for every backend and integration.
2. Lowest latency from key press to pasted text. Every stage has a measured budget (see the latency baseline), and no stage may add a process start, a poll or a copy that a measurement does not justify.
3. Low memory and fast start: one binary, no interpreter in the hot path.
4. Simple code. Plain data structures first; no layer without a second user.

## Layout

```
blood/
  workspace.blood        members: pkg/*
  ARCHITECTURE.md        this file (lead-owned)
  pkg/<name>/            one package, one owner at a time
```

Package names are `lad.<name>` (for "local AI dictation"), so they never collide with Blood's own packages (`audio`, `config`, `http`, `log`).

## Layers

**Libraries** know nothing about the app. Each has its own small `Error` type and returns plain data. They do not depend on `lad.core`. A library may depend on a lower-level library when the alternative is a second copy of the same code (for example `lad.tstt` uses `lad.models` for downloads); no cycles.

| Package | Folder | Ports from Python |
| --- | --- | --- |
| `lad.mic` | `pkg/mic` | `audio.py` (device list, capture), `capture_keep_ready.py` |
| `lad.vad` | `pkg/vad` | `audio.py` (voice detection and segment logic) |
| `lad.tcpp` | `pkg/tcpp` | `gguf.py`, `cohere.py` (transcribe.cpp runtime) |
| `lad.models`, `lad.tstt` | `pkg/models`, `pkg/tstt` | download, cache and readiness parts of `model.py`; `tstt.py` |
| `lad.willow` | `pkg/willow` | `willow.py` |
| `lad.pyhelper` | `pkg/pyhelper`, `src/local_ai_dictation/helper.py` | Blood client for the helper. The Kestrel part of `model.py`, `bark_format.py` (the `model.bark` weight decoder) and `whisper.py` stay in Python behind it |
| `lad.output`, `lad.recordings` | `pkg/output`, `pkg/recordings` | `output.py`, paste helpers in `bridge.py`, `recordings.py` |

**App types**: `lad.core` (`pkg/core`) ports `types.py`, `errors.py`, `backend_state.py`, `config.py`, `gpu.py`. It depends on no other `lad` package.

**App** (second wave, depends on the above): engine registry and session controller, HTTP bridge, doctor, benchmark, command line, desktop window.

## Shared conventions

- **Audio** is mono PCM16: `[i16]` plus a `sample_rate: u32` (16000 unless the caller says otherwise). `lad.mic` produces it, `lad.vad` and every engine consume it. An engine that needs `f32` converts inside itself.
- **Engines** (`lad.tcpp`, `lad.tstt`, `lad.willow`, `lad.pyhelper`) each expose: load or open, `transcribe(samples: [i16], sample_rate: u32)` returning a struct with at least `text: str`, and close. Their `Error` separates at least: model missing, out of memory, output truncated, timed out, runtime failure. The app layer maps these to `lad.core` errors.
- **`lad.mic` does I/O; `lad.vad` does none.** `lad.vad` takes frames in and returns decisions and segments, so it tests without a device.
- **Kept as is**, because other programs and users depend on them: backend ids (`whisper`, `parakeet`, `parakeet-redux`, `bark`, `bark-pro`, `cohere`, `cohere-nano`, `tstt`, `willow`), the state file `$XDG_STATE_HOME/local-ai-dictation/backend.json` and its JSON shape, the config file location and TOML format, where and how recordings are stored, the Hugging Face cache layout (already downloaded models must be reused, not downloaded again), and the bridge's HTTP routes and JSON.
- **GPU rules** from the root `AGENTS.md` carry over: never touch the NVIDIA card unless the selected backend needs it. Check that the NVIDIA driver is loaded before any CUDA path. Set transcribe.cpp's backend selection before it enumerates devices.
- **Native code**: C goes in the package that needs it (`c_sources`), kept small. Prefer static linking, so the app is one file. Blood refuses `$ORIGIN` in link flags.
- **TLS**: Blood's own TLS is unaudited. Network code that carries account data uses the system's TLS library through C.

## Performance rules

- Allocate once, reuse buffers in loops, pass views instead of copies.
- Block on events; no polling loops with sleeps where a blocking read or a wait works.
- No work at start-up that the selected backend does not need.
- Measure before and after any change made for speed (`blood bench`, `blood profile`, `@budget` in tests).

## Checks per package

`blood test`, then once at the end `blood check` and `blood lint`, all clean, run from `blood/`. Each test names the behavior it covers. Expected values come from the Python tests or the documented behavior, not from the Blood code's own output.
