# Hyprland and Waybar

[Install the app](../README.md#install) first, with the launcher in `~/.local/bin`. Then run these commands from the repository.

## Add the hotkey

1. Install the scripts:

   ```bash
   install -Dm755 integrations/bin/local-ai-dictation-bridge ~/.local/bin/local-ai-dictation-bridge
   install -Dm755 -t ~/.config/hypr/scripts integrations/hyprland/*.sh
   ```

2. Add these lines to your Hyprland configuration:

   ```ini
   exec-once = ~/.local/bin/local-ai-dictation-bridge
   bind = SUPER, R, exec, ~/.config/hypr/scripts/local-ai-dictation-toggle.sh
   ```

3. Press `Super+R`, speak, and press it again. The first press starts the bridge if it is not running.

Audio from before the recording starts is lost. Wait for the Waybar color or the start sound before you speak.

## Add the Waybar module

1. Install the script:

   ```bash
   install -Dm755 integrations/waybar/local-ai-dictation-status.py ~/.config/waybar/scripts/local-ai-dictation-status.py
   ```

2. Add the module to your Waybar configuration, and `custom/local_ai_dictation` to a module list:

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

3. Style the states `idle`, `recording`, `transcribing`, `offline`, and `error`:

   ```css
   #custom-local_ai_dictation.recording,
   #custom-local_ai_dictation.transcribing { color: #a6e3a1; }
   #custom-local_ai_dictation.error { color: #f38ba8; }
   ```

A left click starts or stops a recording. A right click opens the model menu, which needs `vicinae`, `walker`, `fuzzel`, `rofi`, or `wofi`. For another picker, set `LOCAL_AI_DICTATION_MENU_CMD`.

For start and stop sounds, set `LOCAL_AI_DICTATION_ASSET_DIR` to the full path of `desktop/electrobun/src/mainview/assets` before Waybar starts.

## Change the paste key

The app pastes with `Ctrl+Shift+V` in common terminals, `Shift+Insert` in Emacs, and `Ctrl+V` everywhere else. To change the key for an app, set this variable for both the bridge and Waybar:

```bash
export LOCAL_AI_DICTATION_PASTE_SHORTCUTS='telega-*=SHIFT+Insert,my-terminal=CTRL+SHIFT+V'
```

Each entry is a window class and a key. `hyprctl activewindow` prints the class. A `*` at the end matches every class that starts with that text. The modifiers are `CTRL`, `SHIFT`, `ALT`, and `SUPER`.

## Keep the microphone ready

If your first word gets cut off, the microphone may be asleep. This rule keeps ALSA microphones open while the bridge runs, without reading audio. It needs WirePlumber 0.5.19 or later, `pw-mon`, and `setpriv`.

```bash
install -Dm644 integrations/wireplumber/50-local-ai-dictation-fast-capture.conf \
  ~/.config/wireplumber/wireplumber.conf.d/50-local-ai-dictation-fast-capture.conf
systemctl --user restart wireplumber
```

## Add the window to the app launcher

```bash
install -Dm644 integrations/applications/local-ai-dictation.desktop \
  ~/.local/share/applications/local-ai-dictation.desktop
```

If the entry does not show up, `~/.local/bin` is not in the `PATH` of your session. Put the full path of the command in `Exec` and `TryExec`.
