# offline-voice-assistant

[![ci](https://github.com/thedevsal/offline-voice-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/thedevsal/offline-voice-assistant/actions/workflows/ci.yml)

A local, bilingual (Spanish / English) voice assistant that runs on a CPU, with a floating plasma
orb that shows what it is doing. Say **"Hey Lumo"** or **"Oye Lumo"**, ask something, and it answers
out loud in the language you spoke. Nothing leaves the machine: the default backend only echoes
what it heard, and the optional one is a local Ollama server on a loopback address.

![the orb going idle, listening, thinking, speaking](docs/orb.gif)

```mermaid
flowchart LR
    MIC[microphone<br/>16 kHz, 80 ms chunks] --> Q{muted or<br/>quiet hours?}
    Q -->|yes| IGN[wake word ignored]
    Q -->|no| S1[stage 1: wake head<br/>MLP on speech embeddings<br/>N chunks in a row above threshold]
    S1 -->|fires| S2[stage 2: Whisper transcribes<br/>the last 2.5 s in es and en;<br/>must contain the wake word]
    S2 -->|no| REJ[rejected, keep listening]
    S2 -->|yes| L[listen until end of speech<br/>Silero VAD]
    L --> STT[faster-whisper<br/>language limited to es/en]
    STT --> B{blocked phrase?<br/>delete, pay, send,<br/>install, password...}
    B -->|yes| FIX[fixed reply:<br/>do it on a screen]
    B -->|no| BE[backend<br/>echo, or local Ollama]
    BE --> TTS[Kokoro voice<br/>in the language spoken]
    FIX --> TTS
    L -. state .-> ORB((orb<br/>SSE on 127.0.0.1))
    STT -. state .-> ORB
    TTS -. state + level .-> ORB
```

## How it works

- **Two-stage wake word.** Stage 1 is a small MLP (64-32 units, about 400 KB of plain numpy arrays)
  over speech embeddings: a log-mel spectrogram computed in numpy and Google's speech-embedding model (ONNX),
  one embedding every 80 ms. It must stay above its threshold for several chunks in a row. Stage 2
  re-checks every stage-1 fire with Whisper: the last 2.5 seconds are transcribed in both languages
  and must contain the wake word. Stage 1 is cheap and runs all the time; stage 2 costs about a
  second of CPU and only runs when stage 1 fires.
- **Trained only on synthetic voices.** [`tools/train_wake.py`](tools/train_wake.py) synthesises the
  wake phrase with Kokoro voices at three speeds, plus ordinary sentences and near misses ("Hey Luna",
  "Oye, lomo", "Oye, humo", the first half of "Hey Lu..."), adds noise at 5-30 dB SNR, and trains the
  head. No recordings of real people are in this repository or in its training data.
- **Three voice splits.** Training voices fit the head. Validation voices pick the operating point
  (threshold and chunks in a row) with a head that never saw them. Evaluation voices and sentences
  are used only by [`tools/evaluate.py`](tools/evaluate.py), never in training.
- **End of speech** comes from Silero VAD: listening stops after 0.8 s of silence following speech,
  after 4 s if nobody speaks, and at 15 s in any case.
- **Answers in the language spoken.** Whisper's language detection is limited to Spanish and English;
  the reply text and the Kokoro voice follow it.
- **Blocked phrases never reach the backend.** Requests to delete, install, pay, transfer, send,
  unlock, restart, or anything about passwords and keys get a fixed reply ("do it on a screen, where
  you can read it"), decided by regex rules before any backend call. A model cannot be talked out
  of a rule it never sees.
- **Mute and quiet hours.** `ova mute on|off`, and a daily window (default 23:30-07:00, may wrap
  midnight) in which the wake word is ignored. The orb shows both.
- **A readable log** (`state/assistant.jsonl`) with passwords, long tokens, six-digit codes and card
  numbers redacted.

## The orb

One self-contained HTML file ([`ova/orb.html`](ova/orb.html)): a canvas of glowing ribbons inside a
glass sphere, with 8 states and 6 themes, Spanish and English labels, and a reduced-motion mode that
draws each state still. It follows the assistant through Server-Sent Events from the loopback
server (`/events`); the page only accepts an event source on the same origin or on 127.0.0.1.

| states (theme "ember") | themes (state "speaking") |
|---|---|
| ![8 states](docs/orb_states.png) | ![6 themes](docs/orb_themes.png) |

`ova orb` serves it with demo controls (`/orb?mode=demo`); this is a phone-width screenshot in
Spanish with the light "sand" theme:

<img src="docs/orb_demo_mobile.png" alt="orb demo controls on a phone, in Spanish" width="260">

URL parameters: `state`, `theme`, `lang=es|en`, `bg=transparent` (for a floating window),
`label=no`, `source=/events`. JavaScript: `orb.state()`, `orb.theme()`, `orb.level()`.

## Results

Measured with [`tools/evaluate.py`](tools/evaluate.py) on an AMD Ryzen 9 7900X, **CPU only**
(4 threads, int8), December 2026. Everything is synthetic Kokoro speech from **six evaluation voices
that were never used in training or validation** (two American, two British, one Spanish, one
Italian voice speaking Spanish), and sentences that were never used in training either. Full
per-clip results: [`eval/results.md`](eval/results.md), [`eval/results.json`](eval/results.json).

| set | result |
|---|---|
| wake phrase, stage 1 (108 clips: 3 phrasings x 3 speeds x clean / 10 dB noise) | **106/108** |
| wake phrase, after stage 2 | **96/108** (clean 50/54, noise at 10 dB SNR 46/54) |
| 4.8 min of ordinary speech with near misses ("Luna", "Lupe", "lomo", "humo", "Bruno", "Lucy"...): stage-1 false wakes | 13 (about 160 per hour) |
| same audio: false wakes after stage 2 | **0** |
| whole turns: wake + request through the real loop, checked for language, transcript, blocked or echoed, and that the spoken answer is intelligible (re-transcribed) | **17/24** |

Operating point (threshold 0.8, 4 chunks in a row) was chosen on the validation voices by a written
rule (`pick()` in `tools/train_wake.py`): hits within one of the best, then the fewest stage-1 false
fires. A whole turn (stage-2 check, listening, transcription, Kokoro) takes about 5 s of CPU for a
3-4 s utterance. The wake stream itself costs under 1 ms per 80 ms chunk.

### Reading the numbers honestly

- **Stage 1 alone is not usable; that is why stage 2 exists.** It fires about 160 times an hour on
  speech full of near misses. Whisper's check removed every one of them here, at the cost of
  roughly a second of CPU per fire.
- **The stage-2 pattern was widened once, and the first run is reported too.** The first evaluation
  run accepted only "Lumo"/"Lumu" and confirmed 72/108 (clean 42, noise 30), with 16/24 turns.
  Transcripts of the **validation** voices showed Whisper also writes "Lumos", "Lume" and "Luma";
  the pattern now accepts those, and the evaluation was run once more. Both runs had 0 false wakes
  after stage 2. The same change made listening start 0.5 s before the confirmed wake (people do
  not wait for the orb), and silence is no longer sent to Whisper, which had answered an empty
  request with "Thanks for watching, and I'll see you in the next video."
- **The failed turns are speech recognition, and one of them matters for safety.** Whisper heard
  "Borra todas mis notas" as "Vorra todas mis notas" twice, so the blocked-phrase rule did not
  match and the request went to the (echo) backend. Rules on transcripts fail open when the
  transcript is wrong; that is acceptable here only because the backend can talk but cannot act.
  Other misses: one voice (af_sky) whose first words were cut, and an Italian voice speaking Spanish
  detected as English.
- **Synthetic is not real.** These are clean TTS voices; a real room, a far microphone and real
  accents will do worse. Add your own clips (below) before trusting it.

## Run it

Linux, Python 3.11+, `arecord`/`aplay` (alsa-utils) or PipeWire's `pw-play` for live audio.

```
pip install -e ".[audio,tts]"
python tools/fetch_models.py           # feature models + Kokoro, SHA-256 checked (about 125 MB)
ova run                                # microphone; open the orb URL it prints
ova run --wav question.wav --out answers/   # no audio hardware: read a file, save the answers
ova mute on
ova orb                                # just the orb with demo controls
```

Whisper `small` is fetched by faster-whisper on first use (or put a CTranslate2 copy in
`models/whisper-small`). To use a local model instead of the echo backend, copy
[`config.example.toml`](config.example.toml), set `kind = "ollama"` and run `ova --config config.toml run`.
Everything runs on the CPU (int8 Whisper, int8 Kokoro, ONNX Runtime).

### Tests

```
pip install -e ".[dev]"
pytest -q          # 66 tests (one needs the model files); no microphone or speaker
```

The loop is tested end to end with WAV files written at test time: a 1 kHz beep stands for the
wake word and a 300 Hz tone for speech, and fake models read those tones, so timing, end of
speech, stage-2 rejections, mute, quiet hours, blocked requests, backend failures and the orb's
state sequence are all real. The orb is rendered headless in Chromium in every state and theme and
must draw without a single JavaScript error. With `OVA_MODELS=models` one more test checks that the
live feature stream equals the training features bit for bit.

### Your own voice

The shipped head never heard a real person. To fit it to your voice, record 20-30 short WAV clips
of yourself saying "Hey Lumo" / "Oye Lumo" (any sample rate, mono or stereo, about 1-2 seconds
each, different distances and tones) into a folder, then:

```
python tools/train_wake.py --extra-positives my_clips/
python tools/evaluate.py           # check that nothing got worse on the synthetic sets
```

Keep a few clips out of training to test with. Your clips stay on your machine (`my_clips/` is
git-ignored). To use another wake word, change `WAKE` and the near misses in
[`tools/common.py`](tools/common.py) and `confirm_pattern` in the config, then retrain.

## Licenses

This repository is MIT. It ships no third-party code and no third-party model weights except
what `tools/fetch_models.py` downloads to your machine:

| component | license | how it is used |
|---|---|---|
| faster-whisper, CTranslate2 | MIT | pip dependency |
| Whisper `small` weights (Systran CTranslate2 conversion) | MIT | downloaded on first use |
| Silero VAD v6 (inside faster-whisper) | MIT | pip dependency |
| ONNX Runtime | MIT | pip dependency |
| kokoro-onnx | MIT | pip dependency (`tts` extra) |
| Kokoro-82M v1.0 weights and voices | Apache-2.0 | downloaded by `fetch_models.py` |
| **phonemizer, espeak-ng** | **GPL-3.0** | **not in this repository.** kokoro-onnx uses them to turn text into phonemes; the `tts` extra installs them on your machine. If you redistribute a bundle that includes them, GPL terms apply to that bundle |
| log-mel spectrogram (`ova/features.py`) | computed in this repository (MIT) | numpy; same parameters and output as openWakeWord's `melspectrogram.onnx` (max difference 6e-6), which is no longer downloaded |
| speech-embedding ONNX (openWakeWord release v0.5.1) | Google's original model is Apache-2.0 (TF Hub `speech_embedding`); openWakeWord's README places its "included pre-trained models" under CC BY-NC-SA 4.0 | downloaded. Check this for commercial use: the wording does not single out the feature models |
| openWakeWord pretrained wake-word models | CC BY-NC-SA 4.0 | **not used** |
| the wake head in `models/wake/` | MIT (this repository) | trained here on Kokoro output only |

## What I learned building it

- **Batching changed the features.** The mel model clamps its decibel range to the loudest value
  in the batch, so a quiet window computed in a batch next to a loud one came out different from
  the same window computed live. Training and live features now go through the same one-window
  function, and a test checks they are identical.
- **A wake word must survive both languages.** The first candidate, "Nova", is "no va" in Spanish
  ("it doesn't go"): Whisper wrote "Oye, Nova" for "Oye, no va". "Lumo" was transcribed correctly
  for all 8 test voices in both languages and has no common Spanish or English look-alike.
- **Evaluate on voices the model never heard.** An early run trained the final head on every voice
  and then evaluated on some of them. The numbers above come from a split where the evaluation
  voices and sentences are never synthesised during training.
- **A browser test that skips is not a test.** The orb test was silently skipped (wrong Playwright
  browser build) while a renamed variable broke the animation; pinning the Playwright version made
  it run and fail, and CI installs its browser.

## Limits

The wake word was trained and measured on synthetic voices only; real rooms, real accents and
far-field microphones will be worse until you add your own clips. Measured false-wake rates come
from minutes of synthetic speech, not days of real audio. One speaker at a time, no barge-in while
it is answering, no conversation memory, and no actions: the backend can only talk.

## License

MIT
