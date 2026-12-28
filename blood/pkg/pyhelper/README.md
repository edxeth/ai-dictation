# lad.pyhelper

Runs the backends that need PyTorch in a small Python process and talks to it over pipes: Whisper (`whisper`) and the Kestrel backends (`parakeet` on CUDA, `parakeet-redux`, `bark`, `bark-pro`). The other end is `src/local_ai_dictation/helper.py`.

```blood
let h = lad.pyhelper.Helper.new(lad.pyhelper.Options {
    command: ["/path/to/.venv/bin/python", "-m", "local_ai_dictation.helper"]
    backend: "whisper"
    environment: std.sys.Env.snapshot()
})
defer lad.pyhelper.Helper.close(move h)
let device = h.load()?            // starts Python and loads the model
h.warmup()?
let t = h.transcribe(samples, 16000)?
```

- Nothing runs before the first `load`, `warmup` or `transcribe`. One helper serves one backend: to switch, `close` it and make another.
- The helper gets `environment` without `WILLOW_*` (the access token), `LOCAL_AI_DICTATION_*`, `TRANSCRIBE_BACKENDS` and `VK_DRIVER_FILES`. Nothing in it reads them. It keeps the rest, such as `CUDA_*`, `LD_LIBRARY_PATH`, `HF_*` and the proxy and certificate variables, which its libraries read. If the helper is to read a new `LOCAL_AI_DICTATION_*` variable, change `is_withheld` in `lib.blood`.
- To transcribe while recording, use `send_audio` (16000 Hz) and then `finish` or `cancel`. The app does not do this: for Whisper on CUDA, the only backend that uses the time, it cost more than it saved. Keep the whole recording: if `send_audio` or `finish` fails, pass it to `transcribe`, which starts a new helper when needed.
- `check(options)` is for the doctor: it starts a helper of its own, tells whether the backend's libraries import and what CUDA offers, and ends it. It loads no model.
- Every call blocks its caller, so call from a task. Cancelling that task ends the call with `.Cancelled`.
- `Error.code` is the code of `errors.py` that the Python app reports. `Error.kind` tells what to do:

| Kind | Meaning | Helper afterwards |
| --- | --- | --- |
| `NotStarted` | `command` cannot be run | none |
| `CudaUnavailable` | `parakeet` without CUDA: use `lad.tcpp` | ended |
| `ModelMissing` | not in the cache, and no download possible | ended |
| `OutOfMemory`, `Failed` | reported by the backend | ended after `load`, else still running |
| `TimedOut`, `Crashed`, `Cancelled` | no usable answer | ended |

The next `load`, `warmup` or `transcribe` starts an ended helper again. A failed transcription is not repeated by itself, because audio that crashes the model once would do so again after another load. There is no kind for truncated output: neither Whisper nor Kestrel reports it.

## Protocol

The app starts the helper with a pipe on stdin and one on stdout. All integers are little-endian.

A request is `u32` payload size, `u8` operation, payload:

| Operation | Payload | Reply |
| --- | --- | --- |
| 1 load | JSON `{"backend": str, "cpu": bool}` | `{"ok": true, "device": "cuda" or "cpu"}` |
| 2 warm up | none | `{"ok": true}` |
| 3 audio | mono PCM16, 16000 Hz | none |
| 4 finish | `u32` sample rate, then mono PCM16 | `{"ok": true, "text": str}` |
| 5 cancel | none | none |
| 6 check | JSON `{"backend": str}` | `{"ok": true, "import_error": str or null, "cuda": {"available": bool, "device_name": str or null, "detail": str}}` |

A reply is `u32` size and that many bytes of JSON. A failure is `{"ok": false, "code": str, "kind": "failed" | "out_of_memory" | "model_missing", "message": str}`.

- The helper handles requests in order. The app sends the next request after the reply.
- Finish transcribes the audio of all audio requests since the last finish or cancel, plus its own. A whole recording is one finish request. After audio requests its sample rate must be 16000.
- Check needs no load. `detail` is there only when CUDA is not available. The helper touches CUDA only while the NVIDIA driver is loaded.
- When stdin ends, the helper exits at once, also during a load or an inference. So it cannot outlive the app. `Helper.close` kills it, which has the same effect.
- Only replies go to the stdout pipe. Whatever a library prints goes to stderr.
- Speech is never written to a file.
