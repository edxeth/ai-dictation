# Blood port: architecture

The Python app in `src/` is ported to [Blood](https://github.com/anomalyco/blood) in this folder: 20 packages, built into two programs and three small check programs. Python stays untouched and releasable, and it is the behavior reference: its source and its tests say what is right, except where `README.md` lists a deliberate difference, such as the stop rule in `pkg/session/tail.blood`. `README.md` also tells how to build the port and what was tested.

## Decisions of the user (2026-12-27)

- Backends that need PyTorch (Parakeet Redux, Bark 3.0, Bark 3.0 Pro, and Parakeet Ultra on CUDA) stay available through a small Python helper process. The Blood app owns everything else.
- The desktop window is rewritten in Blood UI, to replace the Electrobun app.
- The tray icon is our own and works with any bar that follows the StatusNotifierItem standard. Integrations must not assume Waybar.
- Target platforms are Linux and macOS. Windows and WSL are out of scope. The macOS code is written without a Mac and stays marked UNTESTED until someone runs it on one.
- After correct behavior, the latency of recording and transcribing comes first.

The scripts in `integrations/` still call the Python command. They switch only when the user agrees.

## Packages

A package `lad.<name>` is in `pkg/<name>`.

**Libraries** know nothing about the app and do not depend on `lad.core`. Each has its own small `Error` type and returns plain data. One library may use another instead of copying its code; no cycles.

| Package | What it does | Ports from Python |
| --- | --- | --- |
| `lad.mic` | device list, capture at the requested rate, keeps the microphone ready | `audio.py`, `capture_keep_ready.py` |
| `lad.vad` | voice detection and the automatic stop; no I/O, no C | `audio.py`, the WebRTC detector |
| `lad.tcpp` | transcribe.cpp: Parakeet Ultra without CUDA, Cohere 2, Cohere 2 Nano, and the Silero voice detection for Willow | `gguf.py`, `cohere.py` |
| `lad.models` | download and lookup in the Hugging Face cache | `model.py` (cache parts) |
| `lad.tstt` | installs and runs the tstt program | `tstt.py` |
| `lad.willow` | Willow sign-in, login file and streaming | `willow.py` |
| `lad.pyhelper` | client of the Python helper, `src/local_ai_dictation/helper.py` | `bark_format.py` and the Kestrel part of `model.py` stay in Python behind it |
| `lad.output` | text and JSON output, clipboard, paste | `output.py`, paste part of `bridge.py` |
| `lad.recordings` | keeps the audio of dictations on disk | `recordings.py` |
| `lad.tray` | tray icon | tray of the Electrobun app |

**App types**

| Package | What it does | Ports from Python |
| --- | --- | --- |
| `lad.core` | backends, config, errors, saved backend, NVIDIA driver check, and the `Engine` service | `types.py`, `errors.py`, `backend_state.py`, `config.py`, `gpu.py` |

**App**

| Package | What it does | Ports from Python |
| --- | --- | --- |
| `lad.engines` | every backend behind `lad.core.Engine` | `load_engine` and warm-up of `model.py`, `willow_audio.py` |
| `lad.session` | the controller: capture, stop, transcribe, retry, deliver, history | controller of `bridge.py` |
| `lad.bridge` | HTTP server with `/events`, and the toggle client | HTTP part of `bridge.py` |
| `lad.dictation` | the interactive `dictation` command | `dictation.py` |
| `lad.doctor` | the `doctor` report | `doctor.py` |
| `lad.bench` | the `benchmark` command and its text normalization | `benchmark.py` |
| `lad.cli` | program `local-ai-dictation`; also `status` and `toggle` | the command line, and two scripts of `integrations/` |
| `lad.gui` | program `local-ai-dictation-window` | `desktop/electrobun` |
| `lad.checks` | three programs to try the bridge, the microphone and the tray icon by hand; no package may depend on it | nothing |

## How the app is wired

- **Command line.** `lad.cli.main` provides the C services, which cost nothing until used. Each command provides only the layers it needs, so `bridge-toggle` never opens a microphone.
- **Engines.** `lad.engines.Selected(options)` provides `lad.core.Engine` for one backend and starts nothing before `load`. The app runs inside `lad.engines.serve`, which runs Willow's connection in a task beside it. A process serves one backend: transcribe.cpp lists the GPUs once per process. To switch, the bridge restarts.
- **Choice of engine.** Python starts only for the PyTorch backends; for Parakeet Ultra only when the NVIDIA driver is loaded and `--cpu` is not set. If the helper then reports no CUDA, Ultra runs on `lad.tcpp`.
- **Devices of transcribe.cpp.** The library reads them from environment variables, and C allows no change of the environment while other threads run. So each command that can load a model calls `lad.engines.choose_devices` before its first `provide` of an engine and its first `fork`, and `lad.tcpp.load` refuses to run without that. For Willow only the CPU is allowed. For the Cohere backends, Parakeet Ultra and Willow, child programs except the Python helper inherit `TRANSCRIBE_BACKENDS` and `VK_DRIVER_FILES`; none of them uses Vulkan or transcribe.cpp.
- **Quiet before Willow.** Willow can add words such as "Thank you." after speech ends. So `pkg/engines/quiet.blood` listens to all audio that goes to Willow, live, in a replay and from a file, and cuts that quiet. It holds back at most 2 s. When the whole recording is silent and the answer is only a thanks, the engine gives an empty result with `silence_filtered`, and the session files the recording under `blank`. Without the detector Willow gets all the audio. The saved recording always has all of it.
- **Session.** `Controller.run` is one task that does all the work and blocks on events. Requests come from other tasks. `Microphone` and `Desktop` (clipboard, paste, status bar signal) are services, so tests replace them.
- **Bridge.** The main task accepts connections and hands each to a worker task, so a long `stop` blocks nobody. It is a small server of our own, because the default server of Blood's `http` package runs handlers on one thread.
- **Window.** It talks to the bridge over HTTP and `/events` only, so it works with the Python bridge too. One task follows `/events`, two send requests, one serves the tray. It is a program of its own, so that its drawing libraries do not slow every command.
- **Signals.** `dictation` and `bridge` open the SIGINT and SIGTERM watcher before anything starts a thread. An older thread would still die of the signal, and the app with it. On a signal the bridge shuts the controller down and ends the process, also when an inference hangs.

## Conventions

- **Audio** is mono PCM16: `[i16]` and a `sample_rate: u32`, 16000 in the app. An engine that needs `f32` converts inside itself.
- **Errors.** Each library has its own `Error`; `lad.engines` maps those of the engines to `lad.core.AppError` with Python's codes.
- **Kept as in Python,** because other programs and users depend on them: backend ids, `backend.json`, the config file, the Willow login file and its lock, where and how recordings are stored, the Hugging Face cache layout, and the bridge's routes and JSON keys.
- **NVIDIA card.** Never touch it unless the selected backend needs it: check `lad.core.nvidia_driver_loaded()` before any CUDA path, and let `lad.engines.choose_devices` choose the drivers at start-up.
- **Native code** is C in the package that needs it. transcribe.cpp is linked statically. libcurl, PipeWire, PortAudio, D-Bus, Vulkan and FriBidi are opened when they are first needed, so a command that does not use them does not load them.
- **Paste and tstt.** `lad.output.Hyprland` is a service with two layers: Hyprland's socket, or the `hyprctl` program. `lad.tstt` keeps one tstt process loaded for all recordings of a bridge.
- **TLS.** Blood's own TLS is unaudited. Network code that carries account data uses the system's TLS library through libcurl.
- **Platform code** sits behind one small seam per package (`macos.blood`, `*_macos.*`).

## Performance rules

- Allocate once, reuse buffers in loops, pass views instead of copies.
- Block on events; no polling where a blocking read or a wait works.
- No work at start-up that the selected backend or command does not need.
- Measure before and after any change made for speed (`blood bench`, `blood profile`, `@budget` in tests).

## Tests

Each test names the behavior it covers. Expected values come from the Python tests, from Python's own output or from documented behavior, not from the output of the Blood code.
