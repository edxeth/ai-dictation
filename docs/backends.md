# Backends

`local-ai-dictation backend get` prints the saved backend. `backend set NAME` saves another one for the next bridge start. Add `--restart-bridge` to load it now, which also starts a bridge if none is running.

`backend toggle` moves to the next backend in the order of the table in the [README](../README.md#choose-a-model).

To see whether a backend is ready, run:

```bash
local-ai-dictation doctor --backend cohere --check-model-cache
```

## Whisper

The model is `deepdml/faster-distil-whisper-large-v3.5`. The bridge transcribes long recordings while you speak, so only the end is left when you stop.

## Parakeet and Bark

These models run on Kestrel. They transcribe after you stop. On CUDA, each uses about 1.7 GB of GPU memory.

| Backend | Repository | Download | Word error rate |
| --- | --- | --- | --- |
| `parakeet` | `moondream/parakeet-ultra` | Depends on the device | 5.26% |
| `parakeet-redux` | `moondream/parakeet-redux` | 178 MB | 6.01% |
| `bark` | `ConwayResearch/Underdog-Bark-3.0` | 163 MB | 5.50% |
| `bark-pro` | `ConwayResearch/Underdog-Bark-3.0-Pro` | 1.25 GB | 4.95% |

The error rates are averages over 2,308 English clips from the Open ASR Leaderboard test sets, measured on an RTX 3060.

- **Parakeet Ultra without CUDA** runs on `transcribe-cpp`. It uses a Radeon GPU if `vulkan-radeon` is installed (740 MB download), and the CPU otherwise (1.26 GB download).
- **Parakeet Redux** was about 4 times faster than Parakeet Ultra on the CPU when both ran on Kestrel.
- **Bark 3.0** unpacks into a 1.3 GB folder on first load, which takes one to two minutes. The folder is in `~/.cache/local-ai-dictation/models/`.

The app calls Kestrel's Parakeet runtime directly, because its client and engine wrappers send usage telemetry. Before you upgrade the pinned Kestrel version, trace the network traffic of a cached run to confirm that this path still sends none.

## Cohere 2 and Cohere 2 Nano

These models run on `transcribe-cpp` over Vulkan, without CUDA. They leave out fillers and repetitions.

| Backend | NVIDIA GPU | Radeon GPU or CPU | Median for short clips, NVIDIA / Radeon |
| --- | --- | --- | --- |
| `cohere` | 2.35 GB | 1.40 GB | 137 ms / 693 ms |
| `cohere-nano` | 528 MB | 528 MB | 106 ms / 324 ms |

The sizes are downloads. The times are from a laptop with a Ryzen 7 5800H and an RTX 3060.

The app tries the NVIDIA GPU, then the Radeon GPU, then the CPU. It also moves on when the NVIDIA GPU has too little free memory. `--cpu` skips the NVIDIA GPU but can still use the Radeon GPU.

A bridge that uses the NVIDIA GPU keeps it awake. To release it, switch to another backend with `--restart-bridge`.

## tstt

[tstt](https://github.com/spelabs-ai/tstt) runs NVIDIA's `parakeet-tdt_ctc-110m` on the CPU, with up to eight threads. It supports Linux x86_64 only and never opens an NVIDIA device.

On first use, the app downloads tstt v0.2.0 and its 117 MB model into `~/.cache/local-ai-dictation/tstt/v0.2.0/` and checks their SHA256 sums. A run fails after 20 seconds plus one second for each second of audio.

The engine is MIT licensed. The model is NVIDIA's, under CC-BY-4.0.

## Willow Voice

Willow is a cloud service. It receives your audio while you dictate, and your account decides which model it uses. See [Willow sign-in](willow.md).
