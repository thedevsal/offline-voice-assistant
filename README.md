# offline-voice-assistant

[![ci](https://github.com/thedevsal/offline-voice-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/thedevsal/offline-voice-assistant/actions/workflows/ci.yml)

A local, bilingual (Spanish and English) voice assistant that runs on a CPU, for people who want
a voice interface where nothing leaves the machine.

![the orb going idle, listening, thinking, speaking](docs/orb.gif)

## Why it matters

Say "Hey Lumo" or "Oye Lumo", ask something, and it answers aloud in the language you spoke. The
default backend only echoes what it heard; the optional one is a local Ollama server on a
loopback address. A floating plasma orb shows what the assistant is doing.

## Quick start

Linux, Python 3.11+, `arecord`/`aplay` (alsa-utils) or PipeWire's `pw-play` for live audio.

```bash
pip install -e ".[audio,tts]"
python tools/fetch_models.py                 # feature models + Kokoro, SHA-256 checked, about 125 MB
ova run                                      # microphone; open the orb URL it prints
ova run --wav question.wav --out answers/    # no audio hardware: read a file, save the answers
ova mute on
ova orb                                      # the orb alone, with demo controls
pytest -q                                    # after pip install -e ".[dev]"; no microphone needed
```

To use a local model instead of the echo backend, copy
[`config.example.toml`](config.example.toml), set `kind = "ollama"` and run
`ova --config config.toml run`.

## How it works

```mermaid
flowchart TD
    A["Microphone"] --> B["Wake word, stage 1"]
    B --> C["Whisper confirms wake word"]
    C --> D["Transcribe the request"]
    D --> E{"Blocked phrase?"}
    E -->|no| F["Backend answers aloud"]
    E -->|yes| G["Fixed reply aloud"]
```

- **Stage 1** is a small MLP (about 400 KB of numpy arrays) over speech embeddings, one every
  80 ms. It must stay above its threshold for several chunks in a row. It costs under 1 ms per chunk.
- **Stage 2** transcribes the last 2.5 s with Whisper, in both languages, and requires the wake
  word in the text. It costs about a second of CPU and runs only when stage 1 fires.
- **Trained only on synthetic voices.** [`tools/train_wake.py`](tools/train_wake.py) synthesises
  the wake phrase and near misses ("Hey Luna", "Oye, lomo") with Kokoro voices, adds noise at
  5-30 dB SNR, and trains the head. Training, validation and evaluation use separate voices.
- **End of speech** comes from Silero VAD: 0.8 s of silence after speech, 4 s if nobody speaks,
  15 s at most. Whisper's language detection is limited to Spanish and English, and the reply
  voice follows it.
- **Blocked phrases** (delete, install, pay, transfer, send, unlock, restart, passwords, keys)
  get a fixed reply, "do it on a screen, where you can read it", decided by regex before any
  backend call.
- **Mute and quiet hours** (default 23:30-07:00) ignore the wake word; the orb shows both. The
  log (`state/assistant.jsonl`) redacts passwords, long tokens, six-digit codes and card numbers.
- **The orb** is one HTML file ([`ova/orb.html`](ova/orb.html)) with 8 states, 6 themes, Spanish
  and English labels and a reduced-motion mode. It follows the assistant through Server-Sent
  Events on 127.0.0.1.

| states (theme "ember") | themes (state "speaking") |
|---|---|
| ![8 states](docs/orb_states.png) | ![6 themes](docs/orb_themes.png) |

## Results

[`tools/evaluate.py`](tools/evaluate.py), AMD Ryzen 9 7900X, CPU only (4 threads, int8),
synthetic speech from six evaluation voices never used in training or validation. Per-clip
results: [`eval/results.md`](eval/results.md).

| set | result |
|---|---|
| wake phrase, stage 1 (108 clips: 3 phrasings, 3 speeds, clean and 10 dB noise) | 106/108 |
| wake phrase, after stage 2 | 96/108 (clean 50/54, noisy 46/54) |
| 4.8 min of ordinary speech with near misses: false wakes after stage 1 | 13 (about 160 per hour) |
| same audio: false wakes after stage 2 | 0 |
| whole turns through the real loop (language, transcript, blocked or echoed, answer intelligible) | 17/24 |

- Stage 1 alone is not usable; stage 2 removed every false wake here.
- The stage-2 pattern was widened once, after reading transcripts of the validation voices
  ("Lumos", "Lume", "Luma"). The first run scored 72/108 and 16/24 turns, also with 0 false wakes.
- One failed turn matters for safety: Whisper heard "Borra todas mis notas" as "Vorra todas mis
  notas", so the blocked-phrase rule did not match. Rules on transcripts fail open when the
  transcript is wrong; here the backend can talk but cannot act.

Tests: 66 pass without models or audio hardware (WAV files and fake models written at test
time; the orb rendered headless in Chromium in every state and theme). 2 more run with
`OVA_MODELS=models` and check that live features equal training features bit for bit.

## What I learned

- Batching changed the features. The decibel range was clamped to the loudest window in a batch,
  so live and training features differed. Both now use one function, and a test checks it.
- A wake word must survive both languages. "Nova" is "no va" in Spanish; Whisper wrote "Oye,
  Nova" for "Oye, no va". "Lumo" had no common look-alike in either language.
- A browser test that skips is not a test. The orb test was silently skipped while a renamed
  variable broke the animation; pinning the Playwright version made it run and fail.

## Limits

Trained and measured on synthetic voices only. Real rooms, accents and far microphones will do
worse until you add your own clips (`python tools/train_wake.py --extra-positives my_clips/`).
False-wake rates come from minutes of audio, not days. One speaker at a time, no barge-in, no
conversation memory, and no actions: the backend can only talk.

## License

MIT for this repository. Third-party parts are downloaded to your machine, not shipped:

| component | license |
|---|---|
| faster-whisper, CTranslate2, Whisper `small` weights, Silero VAD, ONNX Runtime, kokoro-onnx | MIT |
| Kokoro-82M weights and voices | Apache-2.0 |
| phonemizer, espeak-ng (installed by the `tts` extra) | GPL-3.0; GPL terms apply to any bundle that includes them |
| speech-embedding model (openWakeWord release v0.5.1) | Google's original is Apache-2.0; openWakeWord's README places its included models under CC BY-NC-SA 4.0. Check before commercial use |
| log-mel spectrogram (`ova/features.py`) and the wake head (`models/wake/`) | MIT, made in this repository |
