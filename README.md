# AI Dictation

AI voice dictation with local and cloud transcription for Linux, plus a desktop GUI and system integrations:

- local **Whisper**, **Parakeet Ultra**, **Parakeet Redux**, **Bark 3.0**,
  **Bark 3.0 Pro**, **Cohere 2**, **Cohere 2 Nano**, and **tstt**
  speech-to-text backends
- the **Willow Voice** cloud backend
- a persistent localhost bridge
- a native Electrobun control GUI
- Hyprland hotkeys and a push-updated Waybar module

A port to a compiled language is in progress on a branch; see [Blood port](#blood-port).

The factory default is Whisper. After you select a backend, the choice is
persisted in `~/.local/state/local-ai-dictation/backend.json`. That persisted
choice becomes the effective default for the bridge, GUI, Hyprland shortcut,
and Waybar. If Waybar currently displays `Willow`, Willow is what the next
recording uses.

## Main commands

```bash
local-ai-dictation dictation
local-ai-dictation bridge
local-ai-dictation bridge-toggle
local-ai-dictation gui

local-ai-dictation backend get
# Save the backend for the next bridge start; a running bridge keeps its model:
local-ai-dictation backend set whisper
local-ai-dictation backend set parakeet
local-ai-dictation backend set parakeet-redux
local-ai-dictation backend set bark
local-ai-dictation backend set bark-pro
local-ai-dictation backend set cohere
local-ai-dictation backend set cohere-nano
local-ai-dictation backend set tstt
local-ai-dictation backend set willow
# Save it and restart a running bridge with it now:
local-ai-dictation backend set cohere --restart-bridge
local-ai-dictation backend toggle --restart-bridge

local-ai-dictation willow-session login
local-ai-dictation willow-session status --json
local-ai-dictation devices --json
local-ai-dictation doctor --json
local-ai-dictation doctor --backend willow --check-model-cache --json

local-ai-dictation benchmark --backend whisper --fixture recording.wav --runs 1 --json
local-ai-dictation benchmark --backend parakeet --fixture recording.wav --runs 1 --json
local-ai-dictation benchmark --backend willow --fixture recording.wav --runs 1 --json
```

## Backends

### Whisper

- Factory default
- Local GPU or CPU inference
- Model: `deepdml/faster-distil-whisper-large-v3.5`
- The persistent bridge performs a real inference warmup, then overlaps long
  recordings with timestamped rolling windows so stop only finalizes the tail

### Parakeet Ultra

- Model: `moondream/parakeet-ultra`, with CUDA acceleration and a fallback
  that does not use the NVIDIA GPU
- With CUDA, it uses the direct Parakeet Ultra runtime from `kestrel==0.9.1`,
  not the Photon client or inference-engine wrapper. Those wrappers send machine
  and usage telemetry; this integration does not create them.
- Without CUDA (no NVIDIA driver loaded, CUDA unavailable, or `--cpu`), it runs
  on `transcribe-cpp`, the runtime that Hex uses, with Moondream's weights
  converted to GGUF (`handy-computer/parakeet-ultra-gguf`, pinned):
  - If the Mesa Radeon Vulkan driver is installed
    (`/usr/share/vulkan/icd.d/radeon_icd.json`, Arch package `vulkan-radeon`),
    it runs the Q8_0 file (740 MB) on the Radeon GPU through Vulkan.
  - Otherwise it runs the F16 file (1.26 GB) on eight CPU threads.
  - It allows only that Vulkan driver, or only the CPU, so it never loads the
    NVIDIA driver.
  - On a Ryzen 7 5800H laptop it was 3 to 15 times faster than Kestrel on the
    CPU. The F16 file had the same word error rate as Kestrel; the Q8_0 file
    differed by one word in each of two long clips. On CUDA, Kestrel is about 4
    times faster, so CUDA keeps Kestrel.
  - `doctor --backend parakeet --check-model-cache` shows this fallback as
    `cpu fallback`, with its device and whether its file is cached.
- Downloads weights from Hugging Face on first use. A complete cached model
  loads without network access. No Moondream account or API key is required.
- The persistent bridge performs a real inference warmup. Transcription remains
  batch-based and starts after recording stops; live streaming is not enabled.
- The `parakeet` backend key, desktop controls, and hotkeys are unchanged.

### Parakeet Redux, Bark 3.0, and Bark 3.0 Pro

These three backends use the same Kestrel runtime as Parakeet Ultra. They
use the same direct path, without telemetry. They use CUDA when it is
available and the CPU when it is not. The bridge warms up the model when it
starts. Transcription starts after the recording stops.

| Backend key | Model | Languages | Notes |
| --- | --- | --- | --- |
| `parakeet-redux` | `moondream/parakeet-redux` | 25 | The weights are ternary (each weight is -1, 0, or +1). The download is 178 MB. On the CPU, it was about 4 times faster than Parakeet Ultra in testing. On CUDA, Kestrel expands the weights to full size, so it uses about the same GPU memory as Parakeet Ultra. |
| `bark` | `ConwayResearch/Underdog-Bark-3.0` | English | The download is a packed 163 MB file, `model.bark`. On the first load, the app unpacks it one time into a 1.3 GB checkpoint (a folder of model files). The unpack takes one to two minutes. |
| `bark-pro` | `ConwayResearch/Underdog-Bark-3.0-Pro` | English | The download is 1.25 GB of full-precision bf16 weights. |

The app keeps the unpacked Bark 3.0 checkpoint in
`$XDG_CACHE_HOME/local-ai-dictation/models/`. If `XDG_CACHE_HOME` is not set,
the folder is `~/.cache/local-ai-dictation/models/`.

Other facts about these backends:

- The app pins both Bark repositories to the commits that it was tested with.
  New uploads to these repositories do not change the weights. The Moondream
  repositories follow `main`, as Kestrel does.
- Bark is a fine-tune of Parakeet TDT 0.6B v3, so Kestrel loads it as that
  model. Bark 3.0 does not include `tokenizer.json`. The app uses the NVIDIA
  tokenizer from the revision that Kestrel pins. Bark uses this tokenizer
  without changes.
- The app unpacks `model.bark` with its own decoder in
  `src/local_ai_dictation/bark_format.py`. It does not run the Python files in
  the model repository. The unpacked weights are identical, bit for bit, to
  the output of the `bark_loader.py` script from Underdog.
- If two processes load Bark 3.0 for the first time together, only one of
  them unpacks it. The other process waits and then uses the result.
- Bark has no voice activity head (a part of the model that finds pauses).
  For long recordings, Kestrel splits the audio at quiet points that it finds
  from the sound level. Parakeet Ultra and Parakeet Redux find the pauses with
  the model.

The models were tested on 2,308 clips from the English test sets of the Open
ASR Leaderboard, on an RTX 3060. The scores use the text normalizer of the
leaderboard. The average word error rate was 4.95% for Bark 3.0 Pro, 5.26% for
Parakeet Ultra, 5.50% for Bark 3.0, and 6.01% for Parakeet Redux. Bark 3.0 Pro
was better on meeting speech (AMI) and parliament speech (VoxPopuli). On the
other sets, it had the same result as Parakeet Ultra. On noisy speech, Bark
3.0 Pro and Parakeet Ultra had the same result, and both were better than
Bark 3.0 and Parakeet Redux. For languages other than English, use a
Parakeet model.

### Cohere 2 and Cohere 2 Nano

Cohere Transcribe 2 (backend key `cohere`) and its smaller Nano model
(`cohere-nano`) run on `transcribe-cpp`, in English, with the clean
transcript style (fillers and repetitions removed). They do not use CUDA or
Kestrel. The weights are Apache-2.0 and come from pinned GGUF repositories,
downloaded on first use:

| Backend key | Repository | NVIDIA GPU | Radeon GPU or CPU |
| --- | --- | --- | --- |
| `cohere` | `handy-computer/cohere-transcribe-2.0-gguf` | Q8_0 (2.35 GB) | Q4_K_M (1.40 GB) |
| `cohere-nano` | `handy-computer/cohere-transcribe-2.0-nano-gguf` | Q8_0 (528 MB) | Q8_0 (528 MB) |

- The model runs on the NVIDIA GPU over Vulkan when the NVIDIA kernel module
  is loaded, else on the Radeon GPU through Mesa's `vulkan-radeon`, else on
  eight CPU threads. `--cpu` keeps it off the NVIDIA GPU. Transcripts and
  `doctor` name these devices `dgpu`, `igpu`, and `cpu`.
- If the NVIDIA GPU has too little free memory for the model, it loads on the
  Radeon GPU (else the CPU) instead, and the Waybar tooltip says so.
- While a bridge with a Cohere model runs on the NVIDIA GPU, it keeps the
  NVIDIA device open, as Kestrel on CUDA does, so the GPU stays awake.
  Switching backend with `--restart-bridge` (as the model menu, Waybar and
  the desktop app do) restarts the bridge and closes the device; `backend set`
  alone only saves the choice for the next bridge start.
- On a Ryzen 7 5800H / RTX 3060 Laptop, the median for short clips was 137 ms
  (2B) and 106 ms (Nano) on the NVIDIA GPU, and 693 ms (2B) and 324 ms (Nano)
  on the Radeon GPU.
- `doctor --backend cohere --check-model-cache` shows the planned device and
  whether its file is cached. It plans as the bridge does without `--cpu`.

### tstt

The `tstt` backend runs NVIDIA's parakeet-tdt_ctc-110m (English, int8) with
[tstt](https://github.com/spelabs-ai/tstt) on the CPU only. It never opens an
NVIDIA device.

- On first use, the app downloads the pinned tstt v0.2.0 release (the static
  `tstt-linux-x86_64` program, the 117 MB `accurate.q8.tstt` model, and its
  license file) into `$XDG_CACHE_HOME/local-ai-dictation/tstt/v0.2.0/` (or
  `~/.cache/...`) and checks each file's SHA256. No compiler is needed. Only
  Linux x86_64 is supported.
- Each recording runs the program once, on up to eight threads. A run that
  takes longer than 20 seconds is stopped and fails with an error that names
  the recording.
- Licenses: the tstt engine is MIT. The model is NVIDIA's work under
  CC-BY-4.0; its license file stays next to the model in the cache.

### Willow Voice cloud

- Sends audio only during an active transcription request
- Uses Willow's production binary MessagePack WebSocket protocol
- Converts input to 16 kHz, mono, signed 16-bit PCM
- Sends 512-sample audio packets, followed by a flush packet
- Lets Willow select Frontier Mini or Frontier Pro according to the account
  entitlement; this client does not spoof or select a paid model

Willow is not a downloadable model. It is a cloud service and requires a valid
Willow account plus a refreshable Supabase session.

## Willow authentication

The backend supports Google OAuth through the system browser and also accepts
imported or explicit credentials:

1. Browser-based Google OAuth — recommended for Google-created accounts.
2. An app-owned imported Willow session.
3. `WILLOW_ACCESS_TOKEN` plus optional `WILLOW_USER_ID` — useful for isolated
   or ephemeral environments.

### Sign in with Google OAuth

```bash
local-ai-dictation willow-session login
```

The command opens Willow's normal Google login in the system browser using
Supabase PKCE. After login, copy the complete
`https://willowvoice.com/success-open-app?code=...` URL from the browser address
bar and paste it into the terminal. The callback code is exchanged using the
in-memory PKCE verifier, and only the minimal refreshable session is stored.
If the local bridge is already running, it is restarted automatically so it
loads the new credentials. The official Willow app and Wine are not required.

Treat the callback URL as a short-lived credential: paste it only into the
waiting command, not into chat, logs, or shell history. Each independently
refreshing device must perform its own login; never copy one session file to
multiple active devices.

### Import an official Willow session

Authenticate once in an official Willow application, find its
`supabase-session.json`, then import it:

```bash
local-ai-dictation willow-session import /path/to/supabase-session.json
local-ai-dictation willow-session status --json
local-ai-dictation backend set willow --restart-bridge
```

The importer supports both email/password and OAuth-created Willow accounts.
It deliberately retains only:

- access token
- refresh token
- expiry timestamp
- Willow user ID

OAuth provider tokens, profile fields, email addresses, and unrelated session
metadata are discarded. The canonical session is written to:

```text
~/.local/state/local-ai-dictation/willow-session.json
```

The state directory is mode `0700`; the session is mode `0600`. Access tokens
are refreshed automatically before expiry, rotated refresh credentials are
persisted atomically, and tokens never enter bridge responses, GUI RPC data, or
Waybar output.

Typical official Electron session locations include:

```text
# Windows
%APPDATA%\willow-voice\supabase-session.json

# macOS
~/Library/Application Support/willow-voice/supabase-session.json

# Official Windows app running through Wine
$WINEPREFIX/drive_c/users/$USER/AppData/Roaming/willow-voice/supabase-session.json

# The same Windows file from WSL
/mnt/c/Users/<windows-user>/AppData/Roaming/willow-voice/supabase-session.json
```

A legacy `~/.local/state/willow-linux/supabase-session.json` file is migrated
into the canonical minimal format automatically on first use.

If Willow revokes the refresh token or changes its authentication system,
reauthenticate in an official application and run `willow-session import`
again. The official app and unofficial clients are not needed during normal
operation after a successful import.

## Install

```bash
uv python install 3.12
uv venv --python 3.12
source .venv/bin/activate

# Install the appropriate PyTorch build for your hardware.
uv pip install torch \
  --index-url https://download.pytorch.org/whl/cu130

uv pip install -e '.[test]'
```

Common Linux system dependencies:

- `uv`
- `bun`
- PortAudio / `pyaudio` build dependencies
- PipeWire or PulseAudio capture utilities
- `wl-clipboard` or `xclip`
- WebKitGTK and Electrobun desktop dependencies

Create stable user commands if the repository is installed from a working
checkout:

```bash
install -Dm755 /dev/stdin ~/.local/bin/local-ai-dictation <<EOF
#!/bin/sh
exec "$PWD/.venv/bin/local-ai-dictation" "\$@"
EOF

install -Dm755 integrations/bin/local-ai-dictation-bridge \
  ~/.local/bin/local-ai-dictation-bridge
```

## Configuration

Configuration file:

```text
~/.config/local-ai-dictation/config.toml
```

Example:

```toml
backend = "whisper"
cpu = false
input_device = ""
vad = false
max_silence_ms = 1200
min_speech_ms = 300
vad_mode = 2
format = "text"
output_file = ""
clipboard = true
debug = false
```

Precedence is CLI arguments over environment variables over the TOML file over
the persisted backend/defaults.

Supported environment variables:

- `LOCAL_AI_DICTATION_BACKEND`
- `LOCAL_AI_DICTATION_CPU`
- `LOCAL_AI_DICTATION_INPUT_DEVICE`
- `LOCAL_AI_DICTATION_VAD`
- `LOCAL_AI_DICTATION_MAX_SILENCE_MS`
- `LOCAL_AI_DICTATION_MIN_SPEECH_MS`
- `LOCAL_AI_DICTATION_VAD_MODE`
- `LOCAL_AI_DICTATION_FORMAT`
- `LOCAL_AI_DICTATION_OUTPUT_FILE`
- `LOCAL_AI_DICTATION_CLIPBOARD`
- `LOCAL_AI_DICTATION_DEBUG`
- `LOCAL_AI_DICTATION_BRIDGE_URL`
- `LOCAL_AI_DICTATION_WAYBAR_SIGNAL`
- `LOCAL_AI_DICTATION_WAYBAR_PROCESS`, the name of the process that gets the signal. The default is `waybar`.
- `LOCAL_AI_DICTATION_HYPRLAND_PASTE` — dispatch paste directly from the bridge after clipboard copy
- `LOCAL_AI_DICTATION_PASTE_SHORTCUTS` — paste key per window class, which overrides the defaults (see below)
- `LOCAL_AI_DICTATION_RETAIN_AUDIO` — opt-in private diagnostic WAV retention
- `WILLOW_ACCESS_TOKEN`
- `WILLOW_USER_ID`
- `WILLOW_TRANSCRIBE_URL` — test/development override

The hotkey script `integrations/hyprland/local-ai-dictation-toggle.sh` also reads these variables:

- `LOCAL_AI_DICTATION_BRIDGE_LAUNCHER`, the program that starts the bridge. The default is `~/.local/bin/local-ai-dictation-bridge`.
- `LOCAL_AI_DICTATION_BRIDGE_START_ATTEMPTS`, the number of quarter seconds to wait for a started bridge. The default is 40.
- `LOCAL_AI_DICTATION_HEALTH_CURL_MAX_TIME`, the seconds to wait for a health check. The default is 2.
- `LOCAL_AI_DICTATION_TOGGLE_CURL_MAX_TIME`, the seconds to wait for the toggle. The default is 70.

## GUI and application launcher

Run the GUI directly:

```bash
local-ai-dictation gui
```

The GUI displays the running backend, bridge command, session state,
transcription history, errors, and a model switch control that cycles:

```text
Whisper → Parakeet Ultra → Parakeet Redux → Bark 3.0 → Bark 3.0 Pro → Cohere 2 → Cohere 2 Nano → tstt → Willow Voice → Whisper
```

Switching backend from the GUI restarts the bridge so local model VRAM is released. The GUI
subscribes to `/events` using Server-Sent Events rather than polling bridge
state.

Install the desktop entry for any XDG application launcher:

```bash
install -Dm644 integrations/applications/local-ai-dictation.desktop \
  ~/.local/share/applications/local-ai-dictation.desktop
update-desktop-database ~/.local/share/applications
```

If `local-ai-dictation` is not available in the graphical session's `PATH`,
replace the desktop entry's `Exec` and `TryExec` values with the absolute path
to `~/.local/bin/local-ai-dictation`.

## Arch Linux + Hyprland + Waybar

The `integrations/` directory contains the setup used by this repository's
primary Arch/Hyprland environment:

```text
integrations/bin/local-ai-dictation-bridge
integrations/hyprland/local-ai-dictation-toggle.sh
integrations/hyprland/local-ai-dictation-switch-model.sh
integrations/hyprland/local-ai-dictation-model-menu.sh
integrations/waybar/local-ai-dictation-status.py
integrations/applications/local-ai-dictation.desktop
integrations/wireplumber/50-local-ai-dictation-fast-capture.conf
```

Install the scripts:

```bash
install -Dm755 integrations/bin/local-ai-dictation-bridge \
  ~/.local/bin/local-ai-dictation-bridge
install -Dm755 integrations/hyprland/local-ai-dictation-toggle.sh \
  ~/.config/hypr/scripts/local-ai-dictation-toggle.sh
install -Dm755 integrations/hyprland/local-ai-dictation-switch-model.sh \
  ~/.config/hypr/scripts/local-ai-dictation-switch-model.sh
install -Dm755 integrations/hyprland/local-ai-dictation-model-menu.sh \
  ~/.config/hypr/scripts/local-ai-dictation-model-menu.sh
install -Dm755 integrations/waybar/local-ai-dictation-status.py \
  ~/.config/waybar/scripts/local-ai-dictation-status.py
```

Optional: keep the microphone ready so that speech right after the hotkey is
not cut while the microphone wakes up (WirePlumber 0.5.19 or later). With this
rule, the running bridge keeps ALSA microphones idle instead of suspended:
the device stays open, but no stream runs and no audio is read. When the
bridge stops, the normal suspend timeout applies again. A microphone that is
already suspended when the bridge starts still wakes up once, on the first
recording; it stays ready after that. The bridge needs `pw-mon` and
`setpriv` for this.

```bash
install -Dm644 integrations/wireplumber/50-local-ai-dictation-fast-capture.conf \
  ~/.config/wireplumber/wireplumber.conf.d/50-local-ai-dictation-fast-capture.conf
systemctl --user restart wireplumber
```

Optional cue sounds can be enabled for the Waybar script by exporting the
asset directory before Waybar starts:

```bash
export LOCAL_AI_DICTATION_ASSET_DIR="$PWD/desktop/electrobun/src/mainview/assets"
```

### Hyprland configuration

```ini
# Start one persistent bridge when the session starts.
exec-once = ~/.local/bin/local-ai-dictation-bridge &

# Global start/stop recording shortcut.
bind = SUPER, R, exec, ~/.config/hypr/scripts/local-ai-dictation-toggle.sh
```

The compositor shortcut is the reliable global activation path on Wayland.
The Electrobun window's `Ctrl+Alt+R` fallback works only while the window is
focused unless a desktop portal/global-shortcut implementation is available.

When the Willow session expires, the hotkey script sends a critical
"Willow session expired" notification instead of a raw bridge error. Clicking
the notification's action copies `local-ai-dictation willow-session login`
to the clipboard so the sign-in command can be pasted straight into a terminal
(requires libnotify >= 0.8, a notification daemon with action support such as
dunst, and wl-clipboard or xclip). Every other failure shows the bridge's own
error and the path of the kept recording. When a recording fails before you stop
it, for example because the microphone disappears, the next `Super+R` shows that
error, and the one after it records again.

### Waybar configuration

```jsonc
"custom/local_ai_dictation": {
  "format": "{}",
  "return-type": "json",
  "signal": 8,
  "exec": "~/.config/waybar/scripts/local-ai-dictation-status.py",
  "on-click": "~/.config/hypr/scripts/local-ai-dictation-toggle.sh",
  "on-click-right": "~/.config/hypr/scripts/local-ai-dictation-model-menu.sh",
  "tooltip": true
}
```

The model menu needs a dmenu-style picker: a program that reads the menu lines
on stdin and prints the selected line. The script uses the first one it finds
of `vicinae`, `walker`, `fuzzel`, `rofi`, and `wofi`, with that picker's
own theme. To use another picker, or other flags, set
`LOCAL_AI_DICTATION_MENU_CMD` to the full command, for example
`LOCAL_AI_DICTATION_MENU_CMD="fuzzel --dmenu --lines 6"`. The script splits it
on whitespace and runs it as given. When the script picks Walker,
`LOCAL_AI_DICTATION_WALKER_THEME` still sets the Walker theme. If no picker is
found, the script shows a notification and does nothing. To use the older
cycle, which moves to the next backend on each click, set
`on-click-right` to `~/.config/hypr/scripts/local-ai-dictation-switch-model.sh`.

Add `custom/local_ai_dictation` to a Waybar module list. Example styling:

```css
#custom-local_ai_dictation {
  padding-left: 7px;
  padding-right: 7px;
}

#custom-local_ai_dictation.idle {
  color: @text;
}

#custom-local_ai_dictation.recording,
#custom-local_ai_dictation.transcribing {
  color: @accent;
}

#custom-local_ai_dictation.offline {
  color: @subtext;
}

#custom-local_ai_dictation.error {
  color: @red;
}
```

Behavior:

- Left click or `Super+R`: start/stop recording. Wait for the recording
  color or start sound before speaking. They signal the first microphone
  samples, not the keypress. No audio from before the keypress is buffered.
- On manual stop, the default Linux recorder keeps about 150 ms more audio
  and can extend that to 600 ms if it detects speech. This includes audio
  sent to Willow. Stopping before the mic is ready cancels the recording.
- Right click: the picker shows a menu of all backends and marks the current
  backend. If you select a different backend, the app saves it and restarts
  the bridge one time. Only the selected model loads. If you press Escape or
  select the current backend, nothing changes.
- Display: `󰍬 Whisper`, `󰍬 Parakeet Ultra`, `󰍬 Parakeet Redux`,
  `󰍬 Bark 3.0`, `󰍬 Bark 3.0 Pro`, `󰍬 Cohere 2`, `󰍬 Cohere 2 Nano`,
  `󰍬 tstt`, or `󰍬 Willow`.
- Successful completion: copy the transcript, then ask Hyprland to paste into
  the focused application directly from the bridge; Waybar remains the fallback.
- The paste key depends on the window class of the focused app:
  - `Ctrl+Shift+V` for Ghostty, herdr, kitty, Alacritty, foot, WezTerm,
    Konsole, GNOME Terminal and Ptyxis.
  - `Shift+Insert` for Emacs (class `emacs` or `Emacs`). In Emacs, `Ctrl+V`
    scrolls.
  - `Ctrl+V` for every other app.
- To change the key for an app, set `LOCAL_AI_DICTATION_PASTE_SHORTCUTS` in the
  environment of the bridge and the bar. It holds comma-separated
  `CLASS=MODS+KEY` entries. `hyprctl activewindow` shows the class of the
  focused window. Classes match without regard to case, and a trailing `*`
  matches every class with that prefix. Modifiers are `CTRL`, `SHIFT`, `ALT`
  and `SUPER`; the key is an XKB key name such as `V` or `Insert`. Your entries
  override the defaults. An invalid entry stops the bridge with an error that
  names the entry. Example for Emacs frames started with a custom class:

  ```bash
  export LOCAL_AI_DICTATION_PASTE_SHORTCUTS='telega-*=SHIFT+Insert'
  ```
- State changes signal Waybar with `RTMIN+8`; no timer polling is required.
- The signal goes to the process named `waybar`. For a bar with another process name, set `LOCAL_AI_DICTATION_WAYBAR_PROCESS` to that name.
- `/health` remains available for one-shot status and recovery checks.

The selected backend stays active after logout or reboot.
`local-ai-dictation backend toggle` saves the next backend in a fixed order.
`local-ai-dictation backend toggle --restart-bridge` and
`local-ai-dictation-switch-model.sh` also restart the bridge with that backend,
so each step loads a model:

```text
Whisper → Parakeet Ultra → Parakeet Redux → Bark 3.0 → Bark 3.0 Pro → Cohere 2 → Cohere 2 Nano → tstt → Willow → Whisper
```

## Omarchy and other Hyprland distributions

Omarchy is an Arch/Hyprland environment, so the same bridge, Hyprland, Waybar,
and XDG desktop-entry examples apply. Adjust only:

- absolute repository/virtual-environment paths
- Waybar module placement and theme color names
- the preferred compositor key binding
- audio input routing
- clipboard/paste tools

Coding agents can treat `integrations/` as a working reference rather than
inventing a new state model. Keep the backend state file, bridge HTTP contract,
and `RTMIN+8` notification mechanism intact while adapting paths and visuals.

## WSL

A useful WSL arrangement is:

- run the Python bridge and model backend inside WSL
- expose only the localhost bridge port
- use WSLg/PulseAudio or a configured capture device
- run the Electrobun Windows package on Windows if a native Windows control
  surface is desired
- import a Windows Willow session through `/mnt/c/...` when using Willow

Examples:

```bash
local-ai-dictation doctor --json
local-ai-dictation devices --json
local-ai-dictation bridge --host 127.0.0.1 --port 8765
```

Hyprland and Waybar files are Linux-desktop examples, not requirements for WSL.
Use Windows shortcuts, tray controls, or another client that calls the same
bridge endpoints.

## Recover a dictation

While you record, the bridge writes the audio to
`/tmp/local-ai-dictation-<your user ID>/` (or under `$TMPDIR`).
**This audio stays there, also after a successful dictation**, because a
transcript can miss a part without any error. Only a recording in which the
bridge heard no speech is deleted. The newest 20 of each kind stay:

| Directory | Recordings |
| --- | --- |
| the folder itself | Failed, timed out, interrupted, or with text that is known to be incomplete |
| `blank/` | The model returned no text, often because of noise |
| `delivered/` | Text delivered |

A reboot usually clears `/tmp`, and the system can delete old files there
earlier, so copy a recording that you want to keep. Where `/tmp` is in memory,
the recordings use memory. A minute of audio takes about 2 MB. The files are
readable only by you. To remove them, delete the directory. The error message
gives the path of a failed recording. When the bridge knows that delivered text is incomplete, or that it
could not save all the audio, a warning says so.

Transcribe a kept recording again with any backend:

```bash
local-ai-dictation benchmark --backend willow --runs 1 --fixture /tmp/local-ai-dictation-$UID/dictation-….wav
```

The text is on the `transcript:` line. The command leaves the file in place;
delete it when you have the text.

If Willow ends a session while you still speak, or the connection stalls,
recording continues, and the bridge sends the whole recording to a new session
when you stop. It sends at most 8 seconds of audio per second, because Willow
silently cuts the text when audio arrives much faster. A 6-minute recording thus
takes about 50 seconds; the hotkey and Waybar wait for it. A local model may
take 30 seconds plus 3 seconds for each second that you recorded; after that the
bridge treats it as stuck, reports an error and keeps the audio. For each session
the bridge writes one `Session result` line to its output with the time, audio
length and level, backend, outcome and number of attempts, but no text. For each
Willow answer a `Willow result` line gives the action types and text lengths.

## Bridge API

The bridge binds to localhost by default and exposes:

- `GET /health`
- `GET /session`
- `GET /events` — SSE state stream
- `GET /devices`
- `GET /doctor`
- `POST /session/start`
- `POST /session/stop`
- `POST /session/toggle`
- `POST /session/clear-history`

Do not expose the bridge to an untrusted network without adding authentication
and transport security.

## Operational notes

- The Kestrel models (Parakeet Ultra, Parakeet Redux, Bark 3.0, and Bark 3.0
  Pro) use about 1.7 GB of GPU memory each for weights and inference buffers.
  Keep free GPU memory for other applications, especially on a 6 GB GPU.
- Kestrel is pinned because this integration uses its exported lower-level
  Parakeet TDT runtime. Before an upgrade, repeat GPU/CPU inference and a cached,
  network-traced run to verify that the direct path still avoids telemetry.
- Willow uses cloud processing and does not consume local model VRAM.
- Switching backend with `--restart-bridge` (the menu, Waybar and the desktop
  app use it) restarts the bridge and releases the previous local model.
  `backend set` without the flag only saves the choice.
- The Willow session refreshes without the official Willow application being
  installed.
- Removing the canonical Willow session signs this application out locally but
  does not delete the Willow account.
- The bridge keeps the audio of recent dictations on disk, also of successful
  ones (see [Recover a dictation](#recover-a-dictation)). Set
  `LOCAL_AI_DICTATION_RETAIN_AUDIO=1` only for explicit diagnostics: it also
  keeps the last capture as the microphone and as the model received it, in
  the app's private state directory. All WAV files have mode `0600`.
- Willow requests send active transcription audio to Willow's service.

## Verification

Install the development tools into the existing Python environment and install
the locked desktop dependencies:

```bash
uv pip install -e '.[test]' --group dev
(cd desktop/electrobun && bun install --frozen-lockfile)
make install-hooks
make check
```

`make check` runs Ruff lint and format checks, Vulture, deptry, the complete
Python test suite, and the desktop Oxlint, Oxfmt, Knip, test, and build checks.
Run `make format` to format the Python and desktop sources.

The versioned `.githooks/pre-commit` hook blocks a commit if `make check` fails.
It checks the exact staged tree in a temporary directory, not unstaged or
untracked source files. It reuses the installed `.venv` and desktop
`node_modules`, with Python imports directed to the staged source. It does not
stash, auto-format, or stage your working files. Missing dependencies block the
commit rather than skipping checks.

Run `make install-hooks` once per clone. It sets the repository-local
`core.hooksPath` and refuses to replace an existing hook setup. Include the
Makefile, hook files, and check configuration in the first commit of this setup.
Git can still bypass local hooks with `--no-verify`; server-side required checks
are needed to prevent deliberate bypasses.

Vulture's whitelist records HTTP callbacks and serialized fields that are used
indirectly. deptry records runtime packages loaded through `importlib`. Knip
keeps `rcedit` because the Python Windows installer executes its bundled binary.
Review new findings against real callers before adding an exception.

Useful runtime checks:

```bash
local-ai-dictation backend get
local-ai-dictation willow-session status --json
local-ai-dictation doctor --backend willow --check-model-cache --json
curl -fsS http://127.0.0.1:8765/health | python -m json.tool
```

## Blood port

`blood/` holds a port of this app to [Blood](https://github.com/anomalyco/blood), a compiled language. It is on the branch `blood-migration`, is **not released**, and nothing installs it. The Python app stays the released app, and the scripts in `integrations/` still call it.

The port builds two programs: `local-ai-dictation`, with the commands of the Python app, and `local-ai-dictation-window`, the desktop window. All nine backends are there. It uses the same config file, saved backend, Willow login, model caches, recordings folder and bridge API as the Python app. It targets Linux and macOS; Windows and WSL are not ported. [blood/ARCHITECTURE.md](blood/ARCHITECTURE.md) describes the design.

### What it needs to build

- **Blood 0.0.25** in `~/.blood/bin`
- **For the speech library** (transcribe.cpp): bash, curl, CMake, Ninja, a C++ compiler, and the shader compiler `glslc`. The build downloads 58 MB of pinned sources.
- **For the main program:** Clang, and the headers of PipeWire (with SPA), PortAudio and libcurl
- **For the window also:** the headers of D-Bus, FriBidi, Fontconfig, FreeType, HarfBuzz, Wayland, XCB and xkbcommon, and `wgpu-native` 29. Blood UI treats Wayland, XCB, xkbcommon and `wgpu-native` as optional: without them the window builds but cannot open.
- **For the tests also:** WirePlumber, `pw-play`, `pw-dump`, `pw-cli`, `setpriv`, `prlimit`, `dbus-daemon`, `dbus-monitor`, `dbus-test-tool`, `busctl`, `openssl` and `python3`

The Arch packages on the machine that builds it: `clang cmake ninja shaderc libpipewire portaudio curl dbus fribidi fontconfig freetype2 harfbuzz wayland libxcb libxkbcommon`, and for the tests `pipewire pipewire-audio wireplumber`. `wgpu-native` is not in Arch's own repositories. The PipeWire, FreeType, HarfBuzz and D-Bus headers must be under `/usr/include`, because the manifests name those folders.

### Build and check

```bash
export PATH="$HOME/.blood/bin:$PATH"
make blood-check
make blood-build
```

- `make blood-check` runs `blood check`, `blood lint` and `blood test`. `make check` and the commit hook do not run it.
- `make blood-build` writes both programs to `blood/build/`, which Git ignores. Keep them side by side under these names.
- Both first build the speech library when `blood/pkg/tcpp/native/` does not have it. That takes 5 to 10 minutes, once per checkout. `make blood-native` does only this step.

### Run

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

### Python for the PyTorch backends

Whisper, Parakeet Redux, Bark 3.0 and Bark 3.0 Pro still run in Python, and so does Parakeet Ultra on CUDA. For them the program starts `local_ai_dictation.helper` with the Python at `$LOCAL_AI_DICTATION_PYTHON` (a path, not a bare name), else at `~/.local/share/local-ai-dictation/venv/bin/python` (or under `$XDG_DATA_HOME`). This Python needs the package from [Install](#install). For a checkout, one link is enough:

```bash
mkdir -p ~/.local/share/local-ai-dictation
ln -s "$PWD/.venv" ~/.local/share/local-ai-dictation/venv
```

The other backends need no Python: Cohere 2, Cohere 2 Nano, tstt, Willow, and Parakeet Ultra without CUDA.

### Measured against Python

Measured on 2026-12-27 and 2026-12-28 on one Ryzen 7 5800H / RTX 3060 laptop **while it was busy** (load 19 to 70 on 16 threads). Compare the two columns; do not read the values as a baseline.

| | Blood | Python | How it was measured |
| --- | --- | --- | --- |
| `--help` | 4.3 ms | 154 ms | 30 runs. Another series of 40, at a higher load: 10.1 and 282 ms |
| `backend get` | 4.4 ms | 155 ms | 30 runs. The other series: 11.7 and 173 ms |
| `bridge-toggle`, whole command | 5.3 ms | 192 ms | median of 50 in the least loaded of an independent check's batches. Busier batches gave 5 to 23 ms and 192 to 634 ms; the port's author measured 14.2 and 300 ms |
| Bridge answers a toggle that starts | 0.2 to 0.3 ms | 0.7 to 0.9 ms | medians of 100 HTTP requests, two rounds, test mode without microphone and model |
| `toggle` against the hotkey script | 6.5 to 7.9 ms | 38 to 41 ms | median of 30, two rounds |
| `status` against the Waybar script | 6.9 to 7.2 ms | 65 to 78 ms | median of 30, two rounds |
| Microphone start to first sample | 55 ms | 81 ms | mean of 10 alternating runs, against `pw-record`, with the PipeWire connection already open as in the bridge |
| Stop to text in `dictation` | 0.16 to 0.18 s | 0.25 to 0.33 s | scripted engine that answers at once, measured before the stop rule changed. Of each time, 0.15 s is the extra audio after a stop, which is 0.05 to 0.16 s in Blood now |
| Bridge start to a warm tstt model | 0.10 s | 2.96 s | one run |
| Idle bridge with tstt, resident memory | 117 MB | 701 MB | one bridge each. 112 MB of the 117 are the model file, which now stays loaded; it was 26.5 MB when tstt started for each recording |
| Idle bridge with Willow | 11 to 20 MB | 695 MB | the user's running bridge at three moments; one Python bridge in a sealed test |
| Stop press to text, tstt, 5 s clip | 133 ms in silence, 123 ms in faint noise | 239 and 686 ms with the earlier rule, which is Python's | median of 20, fake microphone |
| Idle bridge with Cohere 2 Nano | 364 MB | 935 MB | one bridge each |
| Idle bridge with Whisper | 1313 MB | 1290 MB | one bridge each, with the Python helper |

- **The models are not faster.** Both apps run the same ones. transcribe.cpp on the CPU showed no clear difference.
- The time from the stop press to the paste was measured with a stand-in for Hyprland only. In a real session it has not been measured.
- The window used 191 MB of resident memory and no measurable CPU time while idle. The Electrobun window was not measured.

### What was tested

- The 435 tests of the port (`make blood-check` prints the count) run without a real microphone, model, clipboard or Willow account. The microphone and tray tests use a private PipeWire and a private D-Bus.
- Python and Blood were compared on the same input: 115 command lines, 22 bridge requests, 21 scripted `dictation` runs, 60 recordings, 471,564 voice decisions, and 1,000 bar and 27 hotkey cases. What differed on purpose is listed below.
- With real models, Whisper, Parakeet Ultra, Bark 3.0 Pro, Cohere 2, Cohere 2 Nano and tstt gave Python's text for the same audio, on the devices of the test machine.
- Whole dictations through the bridge ran with tstt, Cohere 2 Nano and Whisper, with a private microphone and a fake clipboard. For tstt and Whisper one comma differed from Python's text. For tstt the reason is that each run records the clip at a slightly different moment.
- The window was compared with the Electrobun window in pictures, and opened briefly on Hyprland.

### What was not tested

- **The real Willow service, by a test.** The user dictated through it on 2026-12-28 and it worked. Sign-in and refresh ran only against local servers.
- **macOS.** The code for it was never linked or run on a Mac.
- **Parakeet Redux and Bark 3.0** with their real models.
- **A real keyboard and mouse in the window.** Keys and clicks were simulated. Nobody has clicked the real tray icon or tried a screen reader.
- A paste through Hyprland's socket in a real session. The user's dictations of 2026-12-28 used the real clipboard and pasted through `hyprctl`, with a build from before the socket.
- Recording without PipeWire, and desktops other than Hyprland.
- GPU memory running out during a real Cohere load.
- One test failed once in an early run of the whole suite, and its name was not recorded. An independent check then ran the suite 40 times with every test executed again, and all runs passed, so the cause is still unknown.

### Known differences from the Python app

**Commands**

- Shortened options such as `--jso` are refused. Errors are one line instead of a traceback. The Windows packaging commands do not exist.
- `benchmark` warms the model up before the first run, accepts only mono 16-bit WAV files, and also reports memory and the time from stop to text.
- `doctor` does not ask CUDA for backends that do not use it. It reports a missing clipboard program, which Python does not, so it can end with status 3 instead of 0.
- `dictation` ends when its input ends (Ctrl+D). It names the GPU only when the model runs on it.
- `gui --backend NAME` always passes the backend to the bridge that it starts.

**Bridge and models**

- The first model start after an installation or an NVIDIA driver update takes longer (16 to 18 s for the Cohere models on the NVIDIA GPU), because the warm-up also compiles the shaders. Otherwise the first dictation would wait for them.
- Whisper gets the whole recording after the stop. Python also streams to it during the recording. That saved 10 to 40 ms for a recording of 5 s and cost about 350 ms for one of 10 s.
- One tstt process serves all recordings and stays loaded while the app runs. Python starts one for each recording.
- The paste talks to Hyprland's socket, and uses `hyprctl` only when nobody answers there. When Hyprland refuses the shortcut, `paste_dispatched_at` stays empty; Python can report a paste that Hyprland refused.
- The bridge refuses web pages, which the Python bridge serves. It answers with status 403 to every request with an `Origin` header, to every request whose `Sec-Fetch-Site` header is not `none` or `same-origin`, and to every request whose `Host` is not `localhost`, `127.*.*.*` or `[::1]` with the port of the bridge. A request without `Host` is served. So the Electrobun window does not work with this bridge. If `--host` gives it an address that is not a loopback one, only the commands of this program can use it there, not the window, the scripts and curl.
- When `/devices` or `/doctor` fails, the bridge answers with status 500 instead of closing the connection. JSON answers are compact and keep non-ASCII letters.
- Model downloads always show their progress and send no Hugging Face token.
- With a Cohere backend or Parakeet Ultra, the programs that the app starts inherit `TRANSCRIBE_BACKENDS` and `VK_DRIVER_FILES`, which choose the GPUs of transcribe.cpp. Python hides them. The Python helper does not get them.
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
