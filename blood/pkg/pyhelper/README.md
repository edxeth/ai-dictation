# lad.pyhelper

Runs the backends that need PyTorch in a small Python process and talks to it over pipes: Whisper (`whisper`) and the Kestrel backends (`parakeet` on CUDA, `parakeet-redux`, `bark`, `bark-pro`). The other end is `src/local_ai_dictation/helper.py`.

```blood
let h = lad.pyhelper.Helper.new(lad.pyhelper.Options {
    command: ["/path/to/.venv/bin/python", "-m", "local_ai_dictation.helper"]
    backend: "whisper"
})
defer lad.pyhelper.Helper.close(move h)
let device = h.load()?            // starts Python and loads the model
h.warmup()?
let t = h.transcribe(samples, 16000)?
```

- Nothing runs before the first `load`, `warmup` or `transcribe`. One helper serves one backend: to switch, `close` it and make another.
- To transcribe while recording, use `send_audio` (16000 Hz) and then `finish` or `cancel`. Only Whisper on CUDA gets faster by this. Keep the whole recording: if `send_audio` or `finish` fails, pass it to `transcribe`, which starts a new helper when needed.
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

A reply is `u32` size and that many bytes of JSON. A failure is `{"ok": false, "code": str, "kind": "failed" | "out_of_memory" | "model_missing", "message": str}`.

- The helper handles requests in order. The app sends the next request after the reply.
- Finish transcribes the audio of all audio requests since the last finish or cancel, plus its own. A whole recording is one finish request. After audio requests its sample rate must be 16000.
- When stdin ends, the helper exits at once, also during a load or an inference. So it cannot outlive the app. `Helper.close` kills it, which has the same effect.
- Only replies go to the stdout pipe. Whatever a library prints goes to stderr.
- Speech is never written to a file.
