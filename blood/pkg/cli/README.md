# lad.cli

The `local-ai-dictation` program: `dictation`, `devices`, `doctor`, `benchmark`, `bridge`, `bridge-toggle`, `backend`, `willow-session` and `gui`, with the options, output and exit codes of the Python command, and two commands that replace scripts of `integrations/`: `status` and `toggle`. From `blood/`:

```sh
blood build lad.cli.main -o local-ai-dictation
```

Keep that file name: `backend set NAME --restart-bridge` finds a running bridge by its command line.

## The window

`gui` finds or starts the bridge, ends an older window, and runs the window until the user closes it. The window is a program of its own, so that its font and drawing libraries do not slow every other command. `gui` runs

1. `$LOCAL_AI_DICTATION_WINDOW`, when it is set, else
2. `local-ai-dictation-window` in the folder of this program (of the file itself, when a link started it).

```sh
blood build lad.gui.main -o local-ai-dictation-window
```

No test runs the whole command: it ends windows that it finds in the process list, and starts its own file as the bridge. Try a change in a separate process space, for example under `bwrap --unshare-pid --unshare-net`.

## For a status bar and a key binding

- `local-ai-dictation status` prints the JSON line of `integrations/waybar/local-ai-dictation-status.py`, plays its sounds, and pastes a transcript that the bridge did not paste. Both use the same files, so a bar can switch from one to the other.
- `local-ai-dictation toggle` does what `integrations/hyprland/local-ai-dictation-toggle.sh` does: it sends the toggle first, starts the bridge or waits for its model only when that fails, writes failures to `hotkey.log`, and shows them as notifications. After an ended Willow login it runs until the notification closes, because a click on it copies the sign-in command.
- Both take their settings from the environment variables of the scripts; `--help` lists them.

## The Python helper

Whisper, Parakeet Redux, Bark 3.0 and Bark 3.0 Pro run in PyTorch, and Parakeet Ultra does so on CUDA. For them the program starts `PYTHON -m local_ai_dictation.helper`, where `PYTHON` is

1. `$LOCAL_AI_DICTATION_PYTHON`, when it is set. It has to be a path with a `/`, such as `.venv/bin/python`. Else
2. `$XDG_DATA_HOME/local-ai-dictation/venv/bin/python`, by default `~/.local/share/local-ai-dictation/venv/bin/python`.

It has to be a Python in which this repository's package is installed. For a checkout, one link is enough, also for a bridge that the desktop starts without a shell's variables:

```sh
mkdir -p ~/.local/share/local-ai-dictation
ln -s "$PWD/.venv" ~/.local/share/local-ai-dictation/venv
```

- The other backends never look for it.
- For a backend that may need Python, a bare name such as `python3` in the variable ends `dictation`, `doctor`, `benchmark` and `bridge` at once with status 1 and a message. The program does not look for it on `PATH`, where another program could take its place.
- The helper gets the program's environment without the variables of the Willow account. `pkg/pyhelper/README.md` lists what is left out.
- When it does not exist, the model fails to load with a message that names the path and the variable. `dictation` ends with status 1. The bridge keeps running and gives the message to its clients.
- When it exists and the helper ends at once, Python's reason is on standard error.

## Adding an option

An option is in two places: `arguments.blood` reads it, and `help.blood` holds the help page and the usage that a refused command line prints. The pages are the output of Python's `argparse` at 80 columns.
