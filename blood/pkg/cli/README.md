# lad.cli

The `local-ai-dictation` program: `dictation`, `devices`, `doctor`, `bridge`, `bridge-toggle`, `backend` and `willow-session`, with the options, output and exit codes of the Python command. From `blood/`:

```sh
blood build lad.cli.main -o local-ai-dictation
```

Keep that file name: `backend set NAME --restart-bridge` finds a running bridge by its command line.

## The Python helper

Whisper, Parakeet Redux, Bark 3.0 and Bark 3.0 Pro run in PyTorch, and Parakeet Ultra does so on CUDA. For them the program starts `PYTHON -m local_ai_dictation.helper`, where `PYTHON` is

1. `$LOCAL_AI_DICTATION_PYTHON`, when it is set, else
2. `$XDG_DATA_HOME/local-ai-dictation/venv/bin/python`, by default `~/.local/share/local-ai-dictation/venv/bin/python`.

It has to be a Python in which this repository's package is installed. For a checkout, one link is enough, also for a bridge that the desktop starts without a shell's variables:

```sh
mkdir -p ~/.local/share/local-ai-dictation
ln -s "$PWD/.venv" ~/.local/share/local-ai-dictation/venv
```

- The other backends never look for it.
- When it does not exist, the model fails to load with a message that names the path and the variable. `dictation` ends with status 1. The bridge keeps running and gives the message to its clients.
- When it exists and the helper ends at once, Python's reason is on standard error.

## Adding an option

An option is in two places: `arguments.blood` reads it, and `help.blood` holds the help page and the usage that a refused command line prints. The pages are the output of Python's `argparse` at 80 columns.
