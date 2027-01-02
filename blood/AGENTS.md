# blood/AGENTS.md

The port of the app to the Blood language. `ARCHITECTURE.md` lists every package, its layer and the wiring.

- Read `blood guide` and `blood guide traps` before you write Blood; `blood guide list` names the other topics.
- Look up the standard library and Blood's own packages with `blood show --docs SYMBOL`; the source of `std` is not on disk.
- Run `blood` from `blood/`, not from a package folder: the `lad.pyhelper` tests find `../src` from the current folder.
- Copy `pkg/tcpp/native` from another checkout into a new worktree, if there is one; otherwise `make blood-native` builds it for minutes. Without it `blood check` passes, but tests and builds do not link.
- Delete the `AGENTS.md` that `blood new` writes into a new package; this file replaces it.
- Do not merge `package.lock` by hand; run `blood pkg lock`.
- Put a `main` that provides its own services in a package that no other package depends on, as `pkg/checks` does for the programs that try one part by hand; Blood refuses it elsewhere, also with `entry` set.
- Call `lad.core.Engine` from tasks (`fork`), not from `std.sys.Thread.spawn`. Blood refuses that only where the layer is provided, so build `lad.cli.main` after a change to the wiring.
- Open a new C library with `dlopen` on first use, as `pkg/mic/native/mic.c` does. A library that `lad.cli` links is loaded at every start of every command.
- Use `toggle_mods()` in `pkg/gui/draw.blood` as the example for key bindings: on Linux, Blood UI calls the Ctrl key `cmd` and the Super key `ctrl`.
- Generate the macOS code after a change to it with `blood build lad.cli.main --target macos-arm64 --emit ir -o FOLDER`, with a folder outside the repository. It works on Linux and proves neither linking nor behavior, so keep the UNTESTED marks.

## Tests

- Resolve a program with `std.sys.which` before you start it, as `find_program` in `pkg/gui/jobs.blood` does. A bare name is looked up on the real `PATH`, so a test would run the real program instead of its fake.
- Do not call `lad.recordings.directory()` in a test; it is where the user's recordings are.
