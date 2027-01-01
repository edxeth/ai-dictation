# Bridge

`local-ai-dictation bridge` keeps the model loaded and serves the hotkey, Waybar, and the desktop window. It listens on `127.0.0.1:8765`.

## Recover a dictation

The bridge writes each recording to `/tmp/local-ai-dictation-<your user ID>/`, or under `$TMPDIR`. **Recordings stay there after a successful dictation**, because a transcript can miss text without an error. The bridge deletes a recording only if it heard no speech.

| Folder | Recordings, newest 20 of each |
| --- | --- |
| The folder itself | Failed, interrupted, or known to be incomplete |
| `blank/` | The model returned no text, or Willow returned only a closing phrase on noise |
| `delivered/` | Text delivered |

To transcribe a recording again, pass its path and any backend:

```bash
local-ai-dictation benchmark --backend willow --runs 1 --fixture /path/to/recording.wav
```

The text is on the `transcript:` line.

A minute of audio takes about 2 MB, and only you can read the files. A reboot usually clears `/tmp`, so copy a recording that you want to keep. To remove them all, delete the folder.

## Willow and quiet endings

Willow streams audio as you speak. The app checks for speech locally with Silero (a 1.2 MB model downloaded on first use). After speech, it holds back up to two seconds of quiet. If you resume speaking, it sends the pause too. If you stop, it trims sustained quiet, leaving at least 80 ms after the last likely speech. This also applies when replaying a recording. The saved WAV stays complete.

The app ignores an answer consisting only of “Thanks” or “Thank you” when Silero found no likely speech anywhere in the recording. It never deletes those words from a longer answer. If the detector is unavailable, Willow receives the audio as before.

## Long recordings

If the connection to Willow drops, recording continues. When you stop, the bridge replays the recording with the same quiet-ending check, at up to 8 seconds of audio per second. Six minutes of audio take about 50 seconds.

A local model gets 30 seconds plus 3 seconds for each recorded second. After that, the bridge reports an error and keeps the audio.

## API

| Request | Purpose |
| --- | --- |
| `GET /health` | Bridge and model status |
| `GET /session` | Current session and last transcript |
| `GET /events` | State changes, as Server-Sent Events |
| `GET /devices` | Microphones |
| `GET /doctor` | Setup report |
| `POST /session/start` | Start a recording |
| `POST /session/stop` | Stop and transcribe |
| `POST /session/toggle` | Start or stop |
| `POST /session/clear-history` | Clear the transcript history |

The API has no login. Do not expose it to a network.
