# AGENTS.md

Local dictation app: the released Python app in `src/local_ai_dictation`, and its port to the Blood language in `blood/`. Backends: Whisper, Kestrel (Parakeet Ultra and Redux, Bark 3.0 and Pro), transcribe.cpp (Cohere 2 and Nano, `src/local_ai_dictation/cohere.py`), tstt (`src/local_ai_dictation/tstt.py`), and Willow. Without CUDA, Parakeet Ultra runs on transcribe.cpp (`src/local_ai_dictation/gguf.py`).

- Python is the behavior reference for the port. After a change of behavior in `src/`, change the `blood/` package that `blood/ARCHITECTURE.md` names for that file too, or tell the user that the two now differ.
- Do not switch `integrations/` from the Python command to the Blood program without the user's agreement.
- In a manual check, run either app only with a `--port` other than 8765, temporary `HOME`, `XDG_STATE_HOME`, `XDG_CONFIG_HOME` and `TMPDIR`, and a fake `wl-copy` first on `PATH`: the user's own bridge listens on 8765, and a finished dictation replaces the clipboard, also in E2E mode. Do not run `gui` in a check: it ends the user's open window.

## Commands

| Command | What it does |
| --- | --- |
| `.venv/bin/pytest -q` | Python test suite. |
| `make check` | Python and desktop format, lint, dead-code, test, and build gates. Run before handoff. |
| `make blood-check` | Blood gates; `make check` and the commit hook do not run them. Run before handoff of a change in `blood/` or in `src/local_ai_dictation/helper.py`. Needs `~/.blood/bin` on `PATH`. |

## Rules for both apps

- When adding or renaming a backend: `BACKEND_LABELS` in `src/local_ai_dictation/backend_state.py` is the source; update its standalone copies in `integrations/waybar/local-ai-dictation-status.py`, `integrations/hyprland/local-ai-dictation-model-menu.sh`, `integrations/hyprland/local-ai-dictation-switch-model.sh`, `desktop/electrobun/src/shared/backends.ts`, and `Backend` in `blood/pkg/core/backend.blood`.
- When adding a `hyprctl dispatch` call: Hyprland's Lua config manager rejects legacy dispatcher syntax. Probe with `hyprctl eval 'return 1'` (`ok` means Lua) and send the matching form, as `_hyprland_paste_command` in `src/local_ai_dictation/bridge.py` and `Paster.paste` in `blood/pkg/output/paste.blood` do.
- When importing `transcribe_cpp`: set `TRANSCRIBE_BACKENDS` (and `VK_DRIVER_FILES` for RADV) first, as `gguf.open_runtime` does; the import enumerates GPUs once per process and can wake the dGPU. Diagnostics use `find_spec` only (`gguf.check_model_cache`). Tests: `tests/test_gguf.py`. In Blood, reach the library only through `lad.tcpp.load` (`blood/pkg/tcpp/tcpp.blood`), and call `lad.engines.choose_devices`, which sets the same variables, before the first thread of the program.
- When touching CUDA selection or diagnostics: gate every `torch.cuda.*` access with `nvidia_driver_loaded()` from `src/local_ai_dictation/gpu.py`; an unguarded `torch.cuda.is_available()` can invoke `nvidia-modprobe` and wake a disabled dGPU. Blood has its own copy, `lad.core.nvidia_driver_loaded()` in `blood/pkg/core/gpu.blood`; check it before starting the Python helper for Parakeet Ultra and before allowing `lad.tcpp` the NVIDIA card.
