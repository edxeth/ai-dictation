# Changelog

All notable changes to AI Dictation are recorded here. Versions follow [Semantic Versioning](https://semver.org/).

## [1.8.2] - 2027-01-02

### Changed

- Building the Blood port now needs Blood 0.0.30 instead of 0.0.25. Install it with `blood toolchain install 0.0.30`. On ARM64 it also needs Clang 18, or Apple Clang 17 on a Mac. The port is still not released, and the installed Python app does not change (`261d664`, [#2](https://github.com/edxeth/ai-dictation/issues/2)).

## [1.8.1] - 2027-01-02

### Fixed

- Fixed empty dictations clearing the clipboard in the interactive command (`9984098`).

#### Fewer invented closings in Willow dictations
Refs: `9984098`

Willow sometimes added “Thanks” or “Thank you” after you stopped speaking. Both apps now trim trailing silence before sending audio to Willow and keep the full recording. They ignore a standalone “Thanks” or “Thank you” only when the detector hears no speech.

The first Willow start downloads the same 1.2 MB speech detector used by [Hex](https://github.com/anomalyco/hex/blob/2096f79feda2da8405099a78fd3530df4b3220df/src/transcription/models.rs#L210). See [Willow and quiet endings](https://github.com/edxeth/ai-dictation/blob/v1.8.1/docs/bridge.md#willow-and-quiet-endings).

## [1.8.0] - 2027-01-01

### Breaking Changes

- Removed the Whisper model and its `faster-whisper` package. If you had picked Whisper, choose another model with `local-ai-dictation backend set cohere-nano`; until then commands stop with "Invalid backend: 'whisper'". Also replace `whisper` in `config.toml` and in `LOCAL_AI_DICTATION_BACKEND` if you set it there, and install the Waybar and Hyprland scripts again. Model files that were already downloaded stay in the Hugging Face cache (`53f20f3`).

### Changed

- Cohere 2 Nano is now the default model. It applies when you have not picked a model. The first start downloads 528 MB (`53f20f3`).

### Fixed

- Fixed the Blood app getting stuck after transcription on Wayland while the clipboard tried to identify the text type. If copying stalls for two seconds, the app now skips the paste and keeps the transcript in history (`c2da260`).

## [1.7.0] - 2026-12-28

### Added

#### Port to Blood (not released)
Refs: `0ffa94c`…`1832428`

Added a port of the app to Blood, a compiled language, in `blood/`. It has all nine backends, the bridge, the commands and a new desktop window. Commands start in a few milliseconds instead of 150 or more, and the idle bridge needs much less memory with backends that do not use PyTorch. Models that need PyTorch still run in Python, through a small helper process.

Nothing changes for the installed app: the Python app stays the released one, and the integration scripts still call it. The port differs from the Python app on purpose in a few places: it ends a recording sooner after a stop press, its bridge refuses requests from web pages, and Willow refuses an unencrypted address on another machine. The port has not been tried on macOS. See [Blood port](https://github.com/edxeth/ai-dictation/blob/v1.7.0/blood/README.md) for how to build it, what was tested and every difference.

### Removed

- Removed `requirements.txt`, which listed an old `transcribe-cpp` version and missed two required packages. Install with `uv pip install -e .` instead, as the [README](https://github.com/edxeth/ai-dictation/blob/v1.7.0/README.md#install) describes (`de37a94`).

## [1.6.0] - 2026-12-24

### New Features

- **Recover a dictation**: the bridge keeps recent recordings, so you can transcribe one again when text is missing. See [Recover a dictation](https://github.com/edxeth/ai-dictation/blob/v1.6.0/README.md#recover-a-dictation).
- **Long dictations survive a dropped Willow connection**: recording continues, and the bridge sends the whole recording again when you stop.

### Added

- Added a warning when the bridge knows that text may be missing or that it could not save all the audio. The hotkey notification, the Waybar tooltip and the desktop history show it (`b43ce91`).

#### Recordings are kept so you can recover a dictation
Refs: `51440bf`, `b43ce91`, `f575264`

The bridge now writes the audio of every dictation to a private folder, `/tmp/local-ai-dictation-<your user ID>/` (or under `$TMPDIR`), while you speak. Before, it did not keep audio by default. It keeps the newest 20 failed or incomplete recordings, the newest 20 without text in `blank/`, and the newest 20 successful ones in `delivered/`. Successful ones stay because Willow can leave out part of a long dictation without reporting an error. Audio in which the bridge hears no speech is still deleted.

Transcribe a kept file again with `local-ai-dictation benchmark --backend willow --runs 1 --fixture FILE.wav`. A reboot usually clears `/tmp`, so copy a recording that you want to keep. To remove the recordings, delete the folder. See [Recover a dictation](https://github.com/edxeth/ai-dictation/blob/v1.6.0/README.md#recover-a-dictation).

### Fixed

- Fixed a stalled Willow connection that could hang the stop and block new recordings (`b43ce91`).
- Fixed the next `Super+R` hiding a failure that happened while you were recording. It now shows the error first, and the press after that records (`b43ce91`).
- Fixed local models losing the text of a long recording when they needed more than 30 seconds, or 20 seconds for tstt. The bridge now also waits 3 seconds for each second that you recorded, and gives up only on a model that is stuck (`aa8e1f6`).
- Fixed the hotkey script writing transcripts to `hotkey.log` when a toggle failed (`51440bf`).

#### Blank dictations no longer pass as successful
Refs: `51440bf`

When a model returned no text, the bridge reported success, showed nothing and discarded the audio. A blank Willow result is now retried up to two times. If there is still no text, with any model, you see an error with the path of the recording. Blank text no longer replaces your clipboard.

The hotkey notification now shows the bridge's own error instead of always blaming the connection to Willow.

#### Long Willow dictations survive a dropped connection
Refs: `51440bf`, `01c6ba3`

When Willow ended a session early, recording stopped too. Recording now continues until you stop it, and the bridge then sends the whole recording to a new session.

Retries sent the audio all at once, and Willow could then return only the beginning of a long recording as if it were complete. The bridge now sends at most 8 seconds of audio per second, so a 6-minute recording takes about 50 seconds to send again. Time limits for Willow grow with the length of the recording.

Restart the bridge, and copy the updated `local-ai-dictation-toggle.sh` and `local-ai-dictation-status.py` to your Hyprland and bar scripts directories to apply these fixes.

## [1.5.1] - 2026-12-13

### Fixed

#### Recording cues and clipped words on Linux
Refs: `a524185`

The recording indicator and start sound could tell you to speak before the microphone was ready. They now wait for the first audio samples. Pressing `Super+R` again before then cancels the recording without sending late audio to Willow.

To avoid cutting off your last word, the default Linux recorder now captures about 150 ms after you press stop, extending to 600 ms if it detects speech. Willow receives that extra audio too.

Restart the bridge and copy the updated `integrations/waybar/local-ai-dictation-status.py` to your bar’s scripts directory to get the new cue timing.

## [1.5.0] - 2026-12-11

### New Features

- **Faster recording start**: recording begins about 50 ms after Super+R instead of 155-250 ms, so your first words are no longer cut. See [Arch Linux + Hyprland + Waybar](https://github.com/edxeth/ai-dictation/blob/v1.5.0/README.md#arch-linux--hyprland--waybar).
- **Three new local models**: Cohere 2 and Cohere 2 Nano on the NVIDIA or Radeon GPU, and tstt on the CPU. See [Cohere 2 and Cohere 2 Nano](https://github.com/edxeth/ai-dictation/blob/v1.5.0/README.md#cohere-2-and-cohere-2-nano) and [tstt](https://github.com/edxeth/ai-dictation/blob/v1.5.0/README.md#tstt).
- **Per-app paste keys**: set the auto-paste key for each app with `LOCAL_AI_DICTATION_PASTE_SHORTCUTS`, with built-in defaults for terminals and Emacs. See [Waybar configuration](https://github.com/edxeth/ai-dictation/blob/v1.5.0/README.md#waybar-configuration).

### Added

#### Cohere 2, Cohere 2 Nano and tstt backends
Refs: `25009d9`, `b4823f6`

Added three English backends: `cohere` (Cohere 2), `cohere-nano` (Cohere 2 Nano) and `tstt`. They come after Bark 3.0 Pro in the model menu, the switch order and the desktop app, and saved selections of the other backends stay valid. Cohere 2 and Nano run on `transcribe-cpp`, now 0.6.0: on the NVIDIA GPU when it has enough free memory, else on the Radeon GPU, else on the CPU. The Waybar tooltip says when the NVIDIA GPU was too full. tstt runs on the CPU only and never opens the NVIDIA GPU. The first load downloads the pinned model files, 0.1 to 2.4 GB each; see the README for devices, speeds and licenses.

If Cohere cuts a transcript off, the text is still pasted, and the hotkey notification, the Waybar tooltip and the desktop history say so. `doctor --backend cohere --check-model-cache` (or `cohere-nano`, `tstt`) shows the planned device and whether the files are cached.

Reinstall the dependencies to get `transcribe-cpp` 0.6.0, and copy the updated Waybar and Hyprland scripts to see the new models in the menu.

#### Set the paste key for each app
Refs: `2bdda06`

Added `LOCAL_AI_DICTATION_PASTE_SHORTCUTS`, which sets the auto-paste key for an app by its Hyprland window class. It takes comma-separated `CLASS=MODS+KEY` entries, for example `telega-*=SHIFT+Insert`. Classes match without regard to case, a trailing `*` matches every class with that prefix, and your entries override the built-in defaults.

Set the variable in the environment of both the bridge and the bar. An invalid entry stops the bridge with an error that names the entry, instead of pasting with a wrong key.

#### Keep the microphone ready for dictation
Refs: `268588c`

Added an optional WirePlumber rule, `integrations/wireplumber/50-local-ai-dictation-fast-capture.conf`, which keeps ALSA microphones awake while the bridge runs. PipeWire normally puts an idle microphone to sleep after 5 seconds, and waking it delayed the start of each recording by 60-120 ms. With the rule, the microphone stays idle: the device stays open, but no stream runs and no audio is read. When the bridge stops, the normal sleep timeout applies again.

This needs WirePlumber 0.5.19 or later, plus `pw-mon` and `setpriv`. Install the rule as the README describes, then restart WirePlumber and the bridge. A microphone that is already asleep when the bridge starts still wakes up once, on the first recording.

### Fixed

- Fixed a dictation that outlasted the bridge's 30-second stop wait being pasted later, after the hotkey had already reported that the recording was stopped. The bridge now drops such a late result, and the hotkey waits 40 seconds so it reports the bridge's own answer; copy the updated `local-ai-dictation-toggle.sh` to apply that part (`25009d9`).
- Fixed a failed transcription leaving its recording behind in a temporary file. The bridge now deletes it (`25009d9`).
- Fixed JSON transcripts and the bridge history leaving out the device that produced the text (`25009d9`).
- Fixed error messages that repeated their code, such as `MODEL_IMPORT_FAILED: MODEL_IMPORT_FAILED: ...` (`b4823f6`).

#### Auto-paste works in terminals and Emacs
Refs: `8af6927`, `2bdda06`

Fixed auto-paste in apps that do not paste text with Ctrl+V. The bridge sent Ctrl+V to every app except Ghostty. In herdr, Ctrl+V pastes only images, and in Emacs it scrolls the page. The transcript reached the clipboard, but nothing appeared in the app.

The bridge and the Waybar fallback now send Ctrl+Shift+V to Ghostty, herdr, kitty, Alacritty, foot, WezTerm, Konsole, GNOME Terminal and Ptyxis, and Shift+Insert to Emacs. Other apps still get Ctrl+V. Restart the bridge and copy the updated Waybar script to apply the fix.

#### Speech right after the hotkey is recorded
Refs: `268588c`

Fixed lost first words when speech starts right after the hotkey. Recording began 155-250 ms after the key press, so words spoken within that time were missing from the transcript. With the WirePlumber rule above, recording now begins about 50 ms after the press.

- The Hyprland hotkey script sends the toggle first. It waits for the bridge only if the bridge is down or still loading its model.
- The bridge records through PipeWire with `pw-record`, with no format lookup before the stream opens. It falls back to `parec`, then PyAudio. A fallback never starts after you press stop, and a recorder that dies during a recording now shows an error instead of pasting a partial transcript.
- Copy the updated `local-ai-dictation-toggle.sh` to `~/.config/hypr/scripts/` and restart the bridge to apply the fix.

## [1.4.0] - 2026-11-07

### Changed

#### The Waybar model menu works with any dmenu-style picker
Refs: `a6c0d91`

The right-click model menu no longer requires Walker. It opens the first picker it finds of `vicinae`, `walker`, `fuzzel`, `rofi`, and `wofi`. Set `LOCAL_AI_DICTATION_MENU_CMD` to run any other picker command instead. `LOCAL_AI_DICTATION_WALKER_THEME` still applies when the menu opens Walker. When no picker is found, the menu shows a notification instead of doing nothing. Copy the updated `integrations/hyprland/local-ai-dictation-model-menu.sh` to apply the change.

#### Parakeet Ultra runs faster without CUDA
Refs: `864473f`

Without CUDA (no NVIDIA driver loaded, CUDA unavailable, or `--cpu`), Parakeet Ultra now runs on transcribe.cpp, the runtime that Hex uses, instead of on Kestrel's CPU path. If the Mesa Radeon Vulkan driver (`vulkan-radeon`) is installed and exposes a usable Radeon GPU, it runs there. Otherwise it runs on eight CPU threads. On a Ryzen 7 5800H laptop, the median for short clips fell from 1.0 s to 0.26 s on the Radeon GPU and to 0.34 s on the CPU. The CPU path (F16 weights) had the same word error rate as Kestrel; the Radeon path (Q8_0 weights) differed from Kestrel by one word in each of two long clips. This path never loads the NVIDIA driver. With CUDA, Ultra still runs on Kestrel. Parakeet Redux and Bark still use Kestrel's CPU path.

Reinstall the dependencies to get the new `transcribe-cpp` package. The first run without CUDA downloads `parakeet-ultra-Q8_0.gguf` (740 MB, Radeon) or `parakeet-ultra-F16.gguf` (1.26 GB, CPU) from `handy-computer/parakeet-ultra-gguf`. `doctor --backend parakeet --check-model-cache` reports this path as `cpu fallback`. Without CUDA, doctor now fails when that file or package is missing, and no longer fails over a missing Kestrel Ultra cache.

### Fixed

#### Auto-paste works when Hyprland uses a Lua config
Refs: `d7aa806`

Fixed auto-paste on Hyprland sessions that load `hyprland.lua`. The Lua config manager reads `hyprctl dispatch` arguments as Lua and rejected the bridge's `sendshortcut` command. The transcript reached the clipboard, but nothing was pasted into the focused app, and `paste_dispatched_at` stayed `null`.

The bridge and the Waybar fallback paste now check the config manager with `hyprctl eval 'return 1'` before each paste. With a Lua config they send `hl.dsp.send_shortcut`. With a legacy config they send the same `sendshortcut` command as before. Ghostty still gets Ctrl+Shift+V. Restart the bridge and copy the updated Waybar script to apply the fix.

#### Processes that share a Willow session no longer revoke the login
Refs: `946e24d`

Fixed Willow logins that could be revoked when two processes, such as the bridge and a dictation run or the GUI, used the same session file. Willow accepts each refresh token only once and revokes the whole login when a token is used again. Each process kept its own copy of the token, so two refreshes of one session could both use it. After that, Willow requests failed with `WILLOW_AUTH_REQUIRED` until you ran `local-ai-dictation willow-session login` again.

A process now locks the session file before it logs in, imports, migrates, or refreshes a session. Before a refresh, it reads the saved session again. If another process refreshed or a new login was saved, the process uses that session and refreshes only if it is also close to expiry. A new login therefore reaches a running bridge at its next refresh. Sessions given through `WILLOW_ACCESS_TOKEN` still refresh in memory only.

## [1.3.0] - 2026-10-22

### New Features

- **Parakeet Redux, Bark 3.0, and Bark 3.0 Pro**: three more local speech models, including the most accurate English model the app has tested. See [Parakeet Redux, Bark 3.0, and Bark 3.0 Pro](https://github.com/edxeth/ai-dictation/blob/v1.3.0/README.md#parakeet-redux-bark-30-and-bark-30-pro).
- **Waybar model menu**: right-click the Waybar module and pick any model from a Walker menu, with one switch instead of a cycle. See [Waybar configuration](https://github.com/edxeth/ai-dictation/blob/v1.3.0/README.md#waybar-configuration).

### Added

#### Parakeet Redux, Bark 3.0, and Bark 3.0 Pro backends
Refs: `f5bab3b`

Added three local backends that run on the same Kestrel runtime as Parakeet Ultra: `parakeet-redux` (`moondream/parakeet-redux`, ternary weights, 25 languages), `bark` (`ConwayResearch/Underdog-Bark-3.0`, English), and `bark-pro` (`ConwayResearch/Underdog-Bark-3.0-Pro`, English). Select them with `local-ai-dictation backend set <key>`, `--backend <key>`, the config file, or `LOCAL_AI_DICTATION_BACKEND`. The GUI, Waybar widget, and model-switch notifications show their names.

Both Bark repositories are pinned to the tested commits. Bark 3.0 downloads a 163 MB packed `model.bark` file. On first load the app decodes it once, with a vendored decoder, into a checkpoint under `$XDG_CACHE_HOME/local-ai-dictation/models/`. This adds the `constriction` and `safetensors` dependencies.

The backend cycle (`backend toggle` and the GUI switch control) now visits the new backends between Parakeet Ultra and Willow.

#### Waybar model menu
Refs: `f5bab3b`

Added `integrations/hyprland/local-ai-dictation-model-menu.sh`. Bound to the Waybar module's right click, it opens a Walker menu of every backend with the current one marked. Picking a backend switches to it directly, with one bridge restart, so only the chosen model loads. Before this, reaching a backend meant cycling through, and loading, every backend in between.

## [1.2.1] - 2026-10-21

### Fixed

#### Willow recordings stop when Willow ends the session
Refs: `27ff3e3`

Fixed Willow recordings that stayed active after Willow closed the streaming session (`1000 (OK) Session complete`). The bridge kept recording and discarded all later audio. A recording left running looked active in Waybar for hours. When it was stopped, the bridge reported `MODEL_TRANSCRIBE_FAILED` and pasted nothing.

The bridge now stops capture as soon as a connected Willow session ends without a stop request, whether Willow closed it or the network dropped. It logs `Willow ended the session; recording stopped`. Silence is discarded, and the bridge returns to idle. Audio that may contain speech goes through the normal stop path. After a network failure, the bridge retries with the captured audio. After a `Session complete` close, it reports an error and does not retry, so background noise from a forgotten recording is never pasted.

A failed connection at the start of a recording still does not stop capture. The bridge keeps recording and replays the audio into a new session, as before.

## [1.2.0] - 2026-10-04

### Breaking Changes

- Limited Python support to 3.10–3.12; before this release, any version from 3.10 up was accepted. Install with Python 3.12, as the README documents. Reinstall dependencies after you upgrade, because the Parakeet backend now uses Kestrel instead of NeMo (`ee54386`).

### Added

- Added a versioned pre-commit hook. Run `make install-hooks` once per clone. The hook runs `make check` against the staged snapshot and blocks the commit when checks fail or development dependencies are missing (`ee54386`).
- Added `make check`, which runs Ruff, Vulture, deptry, pytest, and the desktop checks, and `make format`, which formats Python and desktop sources (`ee54386`).

### Changed

#### Parakeet Ultra replaces the original local Parakeet model
Refs: `ee54386`

Changed the local Parakeet backend to `moondream/parakeet-ultra`, which runs through Kestrel's direct runtime. It uses CUDA when available and falls back to CPU. It does not construct Photon's telemetry-reporting wrappers. It needs no Moondream account and works offline once the model is cached.

The GUI, Waybar widget, and model-switch notifications now say **Parakeet Ultra**. The `parakeet` backend key and command are unchanged. First use downloads the new weights; the original NVIDIA Parakeet cache is not reused.

### Fixed

- Fixed the desktop GUI falling back to Whisper without notice when Parakeet Ultra or Willow was the saved backend. The GUI now uses the saved selection (`ee54386`).

#### Willow sign-in guidance and bounded connection recovery
Refs: `d5cf394`, `272f6f1`

Fixed expired or rejected Willow sessions showing a raw curl error 22 in the hotkey notification. The bridge now reports `WILLOW_AUTH_REQUIRED`, with `auth_required` and `last_error_code` in the session and health payloads. The hotkey shows a "Willow session expired" notification, and its action copies `local-ai-dictation willow-session login` to the clipboard. The login prompt now shows the pasted callback URL, so you can check it before you submit it.

Fixed a dropped Willow connection at stop losing the recording and showing a truncated JSON popup. Transport failures, including a missing close frame and a DNS name-lookup failure, now get up to two retries, after 1 second and then 2 seconds. Each retry replays the captured audio. Willow finalization stops 20 seconds after you end the recording. The worker is then released, so the next recording can start; this deadline does not apply to Whisper.

An HTTP 401 or 403 socket rejection is treated as a sign-in failure, not a transport retry. Every hotkey request has a time limit, and failures show a plain sentence instead of raw JSON.

### Removed

- Removed unused model adapters, inactive desktop UI and audio paths, obsolete NeMo documentation, and unused dependencies (`ee54386`).

## [1.1.2] - 2026-09-03

### Fixed

- Fixed AI Dictation waking a powered-down NVIDIA GPU through `nvidia-modprobe` when the driver was intentionally unloaded, as on laptops in integrated-GPU-only mode. The bridge, `doctor`, status output, and model loaders now read `/proc/modules` first and use CPU when the driver is not loaded. Systems with the driver loaded use CUDA as before, and `--cpu` still forces CPU (`514b33f`).

## [1.1.1] - 2026-09-01

### Fixed

- Fixed Willow recordings being lost after a transient handshake, timeout, connection, or network failure. The bridge now starts a new session and resends the full captured audio. Version 1.2.0 extended this to two retries (`139a860`).

#### Hyprland hotkey waits for bridge warmup and reports real failures
Refs: `76c9ff3`

Fixed Super+R failing with a misleading HTTP 409 (curl exit 22) when it was pressed right after the bridge started. The toggle script now waits until `/health` no longer reports `model_loading`.

`/session/start`, `/session/stop`, and `/session/toggle` now return a non-2xx status when the session ends in an error state, and the response body keeps the diagnostics. Hotkey failures are logged to `$XDG_STATE_HOME/local-ai-dictation/hotkey.log` and shown with `notify-send` when it is available.

## [1.1.0] - 2026-07-21

### Added

#### Sign in to Willow with Google from the terminal
Refs: `67ea06f`

Added `local-ai-dictation willow-session login`. It signs in Google-created Willow accounts through the system browser with Supabase PKCE, without Wine or the official Willow desktop app. After you sign in, paste the full `https://willowvoice.com/success-open-app?code=…` URL from the browser into the waiting command. Treat that URL as a short-lived credential. Only the minimal refreshable session is saved, with mode `0600`.

A running bridge restarts so it uses the new credentials; `--host` and `--port` select which bridge to restart. Token expiry is stored as an absolute time for both login and refresh, and failure messages include bounded Supabase error detail.

### Fixed

#### Willow no longer drops the first seconds of speech
Refs: `1f805f4`

Fixed the opening 1–2 seconds of every Willow recording being lost. The microphone opened only after Willow's streaming handshake finished.

Capture now starts immediately. Audio captured during the handshake is buffered and sent when the session is ready. If the session ends on its own, `send_audio` drops audio instead of raising out of the recorder; the error is reported when recording finalizes. Whisper is unchanged.

## [1.0.0] - 2026-07-15

### Added

#### Local dictation with Whisper and Parakeet
Refs: `88d428c`…`b365d90`, `58d3e3a`

Added local transcription with Whisper (the default) or NVIDIA Parakeet from a selected microphone. The CLI supports configuration precedence, WebRTC voice activity detection with auto-stop, clipboard delivery, and text or JSON output. It also adds device discovery (`devices`), diagnostics including model-cache checks (`doctor`), and repeatable benchmarks (`benchmark`).

#### Willow Voice cloud transcription
Refs: `704c3ee`

Added Willow Voice as a cloud backend. AI Dictation implements Willow's MessagePack WebSocket protocol. It imports and refreshes Willow sessions and stores credentials privately. The selected backend persists across bridge and desktop restarts. The README documents the privacy boundary between the cloud backend and the local backends.

#### Persistent bridge and desktop GUI
Refs: `e526056`, `c5b1f64`, `1fcb0d0`, `a906d48`, `d17f81e`, `f9dc56d`, `61d37fa`

Added a localhost bridge that keeps the model warm and manages recording sessions, transcript history, backend switching, cancellation, and recovery. It pushes state changes to Waybar with RTMIN signals and to the GUI through an `/events` Server-Sent Events stream; `/health` remains for one-shot checks. A `flock` lock prevents duplicate bridges.

Added the Electrobun desktop GUI with recording controls, paginated transcript history with a clear-history action, model selection, tray controls, and a global shortcut. It starts a bridge when none is running and reuses an existing one.

#### Linux desktop integrations
Refs: `1a9ddbe`, `c2dd993`, `704c3ee`

Added a native Linux GUI (`gui`), an XDG launcher, Hyprland shortcuts, and a Waybar status module with model switching. Added a `bridge-toggle` command for compositor keybinds on Wayland, where Electrobun cannot deliver global shortcuts reliably.

#### Windows GUI with a WSL bridge
Refs: `cdf3a19`…`86c8e55`, `61b7905`, `0bbf89d`, `19012f6`

Added packaging of the desktop GUI for Windows 11 x64 (`gui-package`) while the Python bridge and models run in WSL. `gui-package-verify` runs unattended checks of the packaged window, tray, hotkey, startup, and bridge-recovery flows against a deterministic E2E bridge mode.

### Changed

- Changed the product name to **AI Dictation**. Command, package, configuration, and state names stay `local-ai-dictation`, so existing installs keep working (`d5fec2d`).

#### Transcription overlaps recording
Refs: `459f12b`

Changed transcription to run during recording, which shortens the wait after you stop. Willow receives audio while you speak. On CUDA, Whisper transcribes rolling windows during capture and finalizes only the remaining overlap when you stop.

Local models run a warmup inference before they accept recordings. Hyprland paste is sent as soon as the transcript reaches the clipboard.

### Fixed

- Fixed silence-only recordings producing hallucinated text such as "Thank you." They now return an empty transcript (`a6da3a5`).
- Fixed a normal Willow close (`Session complete`) while the bridge waited for the result being reported as a model failure. The bridge now returns an empty transcript (`b58ae83`).
- Fixed the GUI staying behind a "preparing" overlay while a bridge controlled by Waybar or a hotkey was already recording. The GUI now refreshes bridge state through native RPC when Server-Sent Events are unavailable (`b58ae83`).
- Fixed sessions under WSLg failing with a misleading PortAudio "no default output device" error. The bridge now retries with a concrete input device (`5bcb3cf`).
- Fixed Linux capture losing the last words before stop, and recording cues playing twice (`b452ff0`).

[1.8.2]: https://github.com/edxeth/ai-dictation/compare/v1.8.1...v1.8.2
[1.8.1]: https://github.com/edxeth/ai-dictation/compare/v1.8.0...v1.8.1
[1.8.0]: https://github.com/edxeth/ai-dictation/compare/v1.7.0...v1.8.0
[1.7.0]: https://github.com/edxeth/ai-dictation/compare/v1.6.0...v1.7.0
[1.6.0]: https://github.com/edxeth/ai-dictation/compare/v1.5.1...v1.6.0
[1.5.1]: https://github.com/edxeth/ai-dictation/compare/v1.5.0...v1.5.1
[1.5.0]: https://github.com/edxeth/ai-dictation/compare/v1.4.0...v1.5.0
[1.4.0]: https://github.com/edxeth/ai-dictation/compare/v1.3.0...v1.4.0
[1.3.0]: https://github.com/edxeth/ai-dictation/compare/v1.2.1...v1.3.0
[1.2.1]: https://github.com/edxeth/ai-dictation/compare/v1.2.0...v1.2.1
[1.2.0]: https://github.com/edxeth/ai-dictation/compare/v1.1.2...v1.2.0
[1.1.2]: https://github.com/edxeth/ai-dictation/compare/v1.1.1...v1.1.2
[1.1.1]: https://github.com/edxeth/ai-dictation/compare/v1.1.0...v1.1.1
[1.1.0]: https://github.com/edxeth/ai-dictation/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/edxeth/ai-dictation/releases/tag/v1.0.0
