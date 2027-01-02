.PHONY: check format install-hooks blood-native blood-check blood-build

check:
	.venv/bin/ruff check .
	.venv/bin/ruff format --check .
	.venv/bin/vulture
	.venv/bin/deptry .
	.venv/bin/pytest -q
	cd desktop/electrobun && bun run check

format:
	.venv/bin/ruff check --select I --fix .
	.venv/bin/ruff format .
	cd desktop/electrobun && bun run format

install-hooks:
	sh .githooks/install

# The Blood port (blood/). Not part of `check`: every commit runs that, also on
# machines without Blood. blood/README.md lists what these targets need.
BLOOD ?= blood
BLOOD_NATIVE := blood/pkg/tcpp/native/lib/libtranscribe.a

# Built only when it is missing: it takes minutes and downloads its sources.
$(BLOOD_NATIVE):
	blood/pkg/tcpp/build-native.sh

blood-native: $(BLOOD_NATIVE)

blood-check: blood-native
	cd blood && $(BLOOD) check
	cd blood && $(BLOOD) lint
	cd blood && $(BLOOD) test
	mkdir -p blood/build/checks
	cd blood && $(BLOOD) build lad.checks.bridge.main -o build/checks/bridge
	cd blood && $(BLOOD) build lad.checks.mic.main -o build/checks/mic
	cd blood && $(BLOOD) build lad.checks.tray.main -o build/checks/tray

# `local-ai-dictation gui` looks for the window beside its own file.
blood-build: blood-native
	mkdir -p blood/build
	cd blood && $(BLOOD) build lad.cli.main -o build/local-ai-dictation
	cd blood && $(BLOOD) build lad.gui.main -o build/local-ai-dictation-window
