# Blood port

This folder holds a port of this app to [Blood](https://github.com/anomalyco/blood), a compiled language. It is **not released**, and nothing installs it. The Python app stays the released app, and the scripts in `integrations/` still call it.

The port builds two programs: `local-ai-dictation`, with the commands of the Python app, and `local-ai-dictation-window`, the desktop window. All eight backends are there. It uses the same config file, saved backend, Willow login, model caches, recordings folder and bridge API as the Python app. It targets Linux and macOS; Windows and WSL are not ported. [ARCHITECTURE.md](ARCHITECTURE.md) describes the design.

## What it needs to build

- **Blood 0.0.30** in `~/.blood/bin`. `workspace.blood` pins this version; `blood toolchain install 0.0.30` downloads it.
- **For the speech library** (transcribe.cpp): bash, curl, CMake, Ninja, a C++ compiler, and the shader compiler `glslc`. The build downloads 58 MB of pinned sources.
- **For the main program:** Clang (on ARM64 at least version 18, or Apple Clang 17), and the headers of PipeWire (with SPA), PortAudio and libcurl
- **For the window also:** the headers of D-Bus, FriBidi, Fontconfig, FreeType, HarfBuzz, Wayland, XCB and xkbcommon, and `wgpu-native` 29. Blood UI treats Wayland, XCB, xkbcommon and `wgpu-native` as optional: without them the window builds but cannot open.
- **For the tests also:** WirePlumber, `pw-play`, `pw-dump`, `pw-cli`, `setpriv`, `prlimit`, `dbus-daemon`, `dbus-monitor`, `dbus-test-tool`, `busctl`, `openssl` and `python3`

The Arch packages on the machine that builds it: `clang cmake ninja shaderc libpipewire portaudio curl dbus fribidi fontconfig freetype2 harfbuzz wayland libxcb libxkbcommon`, and for the tests `pipewire pipewire-audio wireplumber`. `wgpu-native` is not in Arch's own repositories. The PipeWire, FreeType, HarfBuzz and D-Bus headers must be under `/usr/include`, because the manifests name those folders.

## Build and check

Run these commands from the root of the repository.

```bash
export PATH="$HOME/.blood/bin:$PATH"
make blood-check
make blood-build
```

- `make blood-check` runs `blood check`, `blood lint` and `blood test`, and builds the three programs of `pkg/checks` into `blood/build/checks/`. Each tries one part by hand: `bridge` serves a bridge without microphone and model, `mic` records one second from the real microphone, and `tray` shows the tray icon. `make check` and the commit hook do not run it.
- `make blood-build` writes both programs to `blood/build/`, which Git ignores. Keep them side by side under these names.
- Both first build the speech library when `blood/pkg/tcpp/native/` does not have it. That takes 5 to 10 minutes, once per checkout. `make blood-native` does only this step.

## Run

```bash
blood/build/local-ai-dictation --help
blood/build/local-ai-dictation dictation
# Beside a running Python bridge, use another port:
blood/build/local-ai-dictation bridge --port 8766
blood/build/local-ai-dictation bridge-toggle --port 8766
```

- `gui` starts a bridge when none answers, closes an open window of this app (also the Electrobun one), and opens the new window.
- `status` and `toggle` are new. They do the work of `local-ai-dictation-status.py` and `local-ai-dictation-toggle.sh` for any bar or key binding.
- The model button of the window runs the `local-ai-dictation` in the window's own folder, else `~/.local/bin/local-ai-dictation`, else the one on `PATH`. At `127.0.0.1:8765` that program restarts the bridge with `~/.local/bin/local-ai-dictation-bridge` if this script exists. The script runs `~/.local/bin/local-ai-dictation`, or `$LOCAL_AI_DICTATION_CLI` if set. While that is the Python app, the button still replaces a Blood bridge with a Python bridge at this address.

## Python for the PyTorch backends

Parakeet Redux, Bark 3.0 and Bark 3.0 Pro still run in Python, and so does Parakeet Ultra on CUDA. For them the program starts `local_ai_dictation.helper` with the Python at `$LOCAL_AI_DICTATION_PYTHON` (a path, not a bare name), else at `~/.local/share/local-ai-dictation/venv/bin/python` (or under `$XDG_DATA_HOME`). This Python needs the package from [Install](../README.md#install). For a checkout, one link is enough:

```bash
mkdir -p ~/.local/share/local-ai-dictation
ln -s "$PWD/.venv" ~/.local/share/local-ai-dictation/venv
```

The other backends need no Python: Cohere 2, Cohere 2 Nano, tstt, Willow, and Parakeet Ultra without CUDA.

## Measured against Python

The models are not faster, because both apps run the same ones. Commands start faster, and the bridge uses less memory with backends that do not need PyTorch.

| | Blood | Python |
| --- | --- | --- |
| `--help` | 4.3 ms | 154 ms |
| `bridge-toggle` | 5.3 ms | 192 ms |
| Microphone start to first sample | 55 ms | 81 ms |
| Idle bridge with tstt | 117 MB | 701 MB |
| Idle bridge with Cohere 2 Nano | 364 MB | 935 MB |

These numbers are from 2026-12-27 and 2026-12-28, on a busy laptop with a Ryzen 7 5800H and an RTX 3060. Compare the two columns only.

## What was tested

`make blood-check` runs the tests without a real microphone, model, clipboard, or Willow account. The port was also compared with Python on the same commands, bridge requests, and recordings. Parakeet Ultra, Bark 3.0 Pro, Cohere 2, Cohere 2 Nano, and tstt gave the same text as Python for the same audio.

## What was not tested

- **The real Willow service, by a test.** The user dictated through it on 2026-12-28 and it worked. Sign-in and refresh ran only against local servers.
- **macOS.** The code for it was never linked or run on a Mac.
- **Parakeet Redux and Bark 3.0** with their real models.
- **A real keyboard and mouse in the window.** Keys and clicks were simulated. Nobody has clicked the real tray icon or tried a screen reader.
- A paste through Hyprland's socket in a real session. The user's dictations of 2026-12-28 used the real clipboard and pasted through `hyprctl`, with a build from before the socket.
- Recording without PipeWire, and desktops other than Hyprland.
- GPU memory running out during a real Cohere load.
- One test failed once in an early run of the whole suite, and its name was not recorded. An independent check then ran the suite 40 times with every test executed again, and all runs passed, so the cause is still unknown.

## Known differences from the Python app

**Commands**

- Shortened options such as `--jso` are refused. Errors are one line instead of a traceback. The Windows packaging commands do not exist.
- `benchmark` warms the model up before the first run, accepts only mono 16-bit WAV files, and also reports memory and the time from stop to text.
- `doctor` does not ask CUDA for backends that do not use it. It reports a missing clipboard program, which Python does not, so it can end with status 3 instead of 0.
- `dictation` ends when its input ends (Ctrl+D). It names the GPU only when the model runs on it.
- `gui --backend NAME` always passes the backend to the bridge that it starts.

**Bridge and models**

- The first model start after an installation or an NVIDIA driver update takes longer (16 to 18 s for the Cohere models on the NVIDIA GPU), because the warm-up also compiles the shaders. Otherwise the first dictation would wait for them.
- One tstt process serves all recordings and stays loaded while the app runs. Python starts one for each recording.
- The paste talks to Hyprland's socket, and uses `hyprctl` only when nobody answers there. When Hyprland refuses the shortcut, `paste_dispatched_at` stays empty; Python can report a paste that Hyprland refused.
- The bridge refuses web pages, which the Python bridge serves. It answers with status 403 to every request with an `Origin` header, to every request whose `Sec-Fetch-Site` header is not `none` or `same-origin`, and to every request whose `Host` is not `localhost`, `127.*.*.*` or `[::1]` with the port of the bridge. A request without `Host` is served. So the Electrobun window does not work with this bridge. If `--host` gives it an address that is not a loopback one, only the commands of this program can use it there, not the window, the scripts and curl.
- When `/devices` or `/doctor` fails, the bridge answers with status 500 instead of closing the connection. JSON answers are compact and keep non-ASCII letters.
- Model downloads always show their progress and send no Hugging Face token.
- With a Cohere backend, Parakeet Ultra or Willow, the programs that the app starts inherit `TRANSCRIBE_BACKENDS` and `VK_DRIVER_FILES`, which choose the GPUs of transcribe.cpp (none for Willow). Python hides them. The Python helper does not get them.
- PulseAudio's `parec` is not used. Without PipeWire, the app records through PortAudio.
- After a stop press, recording goes on for 160 ms, or 50 to 100 ms if you were already quiet, and longer only while you still speak (600 ms at most). In the first second of a recording nothing counts as quiet, so the wait is at least 160 ms. Python waits for a pause of 150 ms, which background noise can hold off until 600 ms.

**Willow**

- Each session reads the login file again, so a new sign-in counts without a restart of the bridge.
- `WILLOW_TRANSCRIBE_URL` has to start with `wss://`, or with `ws://` and `localhost`, `127.*.*.*` or `[::1]`. Python also sends the login unencrypted to other machines. A `ws://` connection ignores the proxy variables.
- The connection uses no message compression, sends no `User-Agent`, and does not ping the server. It notices a dead connection when sending stalls for 10 seconds or the result does not come.

**Window**

- Text can be selected within one transcript or log only, by dragging: no double-click and no Ctrl+A.
- There is no blur behind panels, and the background grid and hover movement are missing. Fonts can differ.
- The tray's "Open" hides and shows a covered window to bring it to the front, so it can blink or move.
- If the desktop also passes its own Ctrl+Alt+R shortcut on to the window, one press may toggle twice (untested).

**Kept from Python**

- Listing microphones opens every sound card, also the HDMI audio of an NVIDIA card. Whether this wakes a sleeping GPU is untested.
- A failing `wl-copy` is not reported, so the paste can insert the old clipboard.
