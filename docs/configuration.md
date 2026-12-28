# Configuration

The app reads `~/.config/local-ai-dictation/config.toml`. Every setting is optional. These are the defaults:

```toml
cpu = false
input_device = ""       # Index or exact name from "local-ai-dictation devices"
vad = false             # Stop by itself after a silence
max_silence_ms = 1200
min_speech_ms = 300
vad_mode = 2            # 0 to 3. Higher filters out more non-speech.
format = "text"         # Or "json"
output_file = ""
clipboard = true
debug = false
```

You can also set `backend` here. It then overrides the model that you pick in the menu or with `backend set`, so leave it out if you switch models.

A command-line option wins over an environment variable, which wins over the file. The saved backend comes last.

## Environment variables

Each setting has a variable: `LOCAL_AI_DICTATION_` and the name in capitals, such as `LOCAL_AI_DICTATION_MAX_SILENCE_MS`.

### Bridge

| Variable | Meaning |
| --- | --- |
| `LOCAL_AI_DICTATION_HYPRLAND_PASTE` | `1` pastes through Hyprland after the copy. The launcher script sets it. |
| `LOCAL_AI_DICTATION_PASTE_SHORTCUTS` | [Paste key for each app](hyprland.md#change-the-paste-key) |
| `LOCAL_AI_DICTATION_WAYBAR_SIGNAL` | Number of the real-time signal for the bar. The launcher script sets `8`. |
| `LOCAL_AI_DICTATION_WAYBAR_PROCESS` | Process that gets the signal. Default: `waybar`. |
| `LOCAL_AI_DICTATION_RETAIN_AUDIO` | `1` also keeps the last capture for diagnosis, in the state directory. |
| `WILLOW_ACCESS_TOKEN`, `WILLOW_USER_ID` | Willow login without a session file |
| `WILLOW_TRANSCRIBE_URL` | Another Willow server, for tests |

### Scripts and desktop window

| Variable | Meaning |
| --- | --- |
| `LOCAL_AI_DICTATION_BRIDGE_URL` | Bridge address. Default: `http://127.0.0.1:8765`. |
| `LOCAL_AI_DICTATION_CLI` | Command that the bridge launcher and model scripts run. Default: `~/.local/bin/local-ai-dictation`. |
| `LOCAL_AI_DICTATION_MENU_CMD` | Picker for the model menu, such as `fuzzel --dmenu --lines 6` |
| `LOCAL_AI_DICTATION_WALKER_THEME` | Theme when the menu uses Walker |
| `LOCAL_AI_DICTATION_ASSET_DIR` | Folder with the cue sounds for Waybar |
| `LOCAL_AI_DICTATION_BRIDGE_LAUNCHER` | Program with which the hotkey starts the bridge. Default: `~/.local/bin/local-ai-dictation-bridge`. |
| `LOCAL_AI_DICTATION_BRIDGE_START_ATTEMPTS` | Quarter seconds that the hotkey waits for a started bridge. Default: 40. |
| `LOCAL_AI_DICTATION_HEALTH_CURL_MAX_TIME` | Seconds that the hotkey waits for a health check. Default: 2. |
| `LOCAL_AI_DICTATION_TOGGLE_CURL_MAX_TIME` | Seconds that the hotkey waits for a toggle. Default: 70. |

The [desktop README](../desktop/electrobun/README.md#environment-overrides) lists the variables of the window.
