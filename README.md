# AI Dictation

Press a key, speak, and press it again. AI Dictation pastes what you said into the focused app.

It runs on Linux. Eight speech models run on your own machine, and Willow Voice runs in the cloud. You can use it from a terminal, a desktop window, or a Hyprland hotkey with a Waybar indicator. Auto-paste needs Hyprland. Elsewhere, the text goes to the clipboard.

## Install

You need [uv](https://docs.astral.sh/uv/), the PortAudio headers, PipeWire or PulseAudio, and `wl-clipboard` or `xclip`. The desktop window also needs [Bun](https://bun.sh/) and WebKitGTK.

```bash
git clone https://github.com/edxeth/ai-dictation.git
cd ai-dictation
uv venv --python 3.12
source .venv/bin/activate

# For an NVIDIA GPU. For other hardware, pick the build at pytorch.org.
uv pip install torch --index-url https://download.pytorch.org/whl/cu130
uv pip install -e .
```

To run the command outside the virtual environment, add a launcher to `~/.local/bin`:

```bash
install -Dm755 /dev/stdin ~/.local/bin/local-ai-dictation <<EOF
#!/bin/sh
exec "$PWD/.venv/bin/local-ai-dictation" "\$@"
EOF
```

Check the setup:

```bash
local-ai-dictation doctor
```

## Use it

For dictation in a terminal, run this command and press Enter to start and stop:

```bash
local-ai-dictation dictation
```

For the desktop window, run `local-ai-dictation gui`.

For a global hotkey, follow [Hyprland and Waybar](docs/hyprland.md). On another desktop, keep `local-ai-dictation bridge` running and bind a key to `local-ai-dictation bridge-toggle`. The bridge is a local server that keeps the model loaded between dictations.

If text is missing, you can [recover the recording](docs/bridge.md#recover-a-dictation). The bridge keeps recent audio in `/tmp`, also after a successful dictation.

## Choose a model

Whisper is the default. Local models download on first use.

| Backend | Model | Languages | Runs on |
| --- | --- | --- | --- |
| `whisper` | Whisper (Distil large-v3.5) | English | NVIDIA GPU or CPU |
| `parakeet` | Parakeet Ultra | 25 | NVIDIA GPU, Radeon GPU, or CPU |
| `parakeet-redux` | Parakeet Redux | 25 | NVIDIA GPU or CPU |
| `bark` | Bark 3.0 | English | NVIDIA GPU or CPU |
| `bark-pro` | Bark 3.0 Pro | English | NVIDIA GPU or CPU |
| `cohere` | Cohere 2 | English | NVIDIA GPU, Radeon GPU, or CPU |
| `cohere-nano` | Cohere 2 Nano | English | NVIDIA GPU, Radeon GPU, or CPU |
| `tstt` | tstt | English | CPU |
| `willow` | Willow Voice | Set by Willow | Cloud, [needs an account](docs/willow.md) |

To save a choice and restart the bridge with it, run:

```bash
local-ai-dictation backend set bark-pro --restart-bridge
```

[Backends](docs/backends.md) has the download sizes, accuracy, and GPU memory.

## Documentation

- [Backends](docs/backends.md)
- [Willow sign-in](docs/willow.md)
- [Configuration](docs/configuration.md)
- [Hyprland and Waybar](docs/hyprland.md)
- [Bridge: API and kept recordings](docs/bridge.md)
- [Desktop window, Windows, and WSL](desktop/electrobun/README.md)
- [Blood port](blood/README.md), an unreleased rewrite in a compiled language

Run `local-ai-dictation COMMAND --help` for the options of a command.

## Development

```bash
uv pip install -e '.[test]' --group dev
(cd desktop/electrobun && bun install --frozen-lockfile)
make install-hooks
make check
```

`make check` runs the linters, the tests, and the desktop build. The commit hook runs it on the staged files. `make format` formats the code.

## License

[MIT](LICENSE)
