"""The listening loop. Every part is passed in, so tests can run it with fakes and no audio hardware."""

import re
import shutil
import subprocess
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from . import safety
from .replies import reply

RATE = 16000
CHUNK = 1280
CONFIRM_CHUNKS = 31   # ~2.5 s of audio before the wake word fires are re-checked by speech recognition
SEED_CHUNKS = 6       # ~0.5 s before the confirmed fire is kept: people start talking right after the wake word


@dataclass
class Turn:
    heard: str
    language: str
    kind: str            # answered | blocked | echo | empty | failed
    answer: str
    stop: str            # why listening ended: end | no_speech | max | eof
    listen_s: float


@dataclass
class Assistant:
    detector: object          # WakeDetector-like: push(chunk16) -> (prob, fired)
    confirm: object           # audio_f32 -> bool  (stage 2)
    endpointer: object        # done(audio_f32) -> None | reason
    stt: object               # transcribe(audio_f32) -> (text, language)
    speak: object             # (text, language) -> audio played or saved; returns its path or None
    backend: object           # ask(text, language) -> str
    bus: object               # publish(**event)
    log: object               # log(event, **data)
    quiet: object             # () -> None | "muted" | "quiet"
    wake_pattern: str = ""    # stripped from the start of what was heard
    turns: list = field(default_factory=list)
    stats: dict = field(default_factory=lambda: {"stage1": 0, "confirmed": 0, "rejected": 0, "ignored": 0})
    last_language: str = "es"

    def answer(self, text: str, language: str) -> tuple[str, str]:
        if not text.strip():
            return "empty", reply("empty", language)
        hit = safety.blocked(text)
        if hit:
            self.log("blocked", matched=hit)
            return "blocked", reply("blocked", language)
        try:
            out = self.backend.ask(text, language)
        except (OSError, ValueError, KeyError) as e:
            self.log("backend_failed", error=f"{type(e).__name__}: {e}")
            return "failed", reply("failed", language)
        return ("echo" if getattr(self.backend, "name", "") == "echo" else "answered"), out

    def strip_wake(self, text: str) -> str:
        if not self.wake_pattern:
            return text
        return re.sub(rf"^\W*(?:(?:hey|oye)\W+)?(?:{self.wake_pattern})[\s,.!¡?¿]*", "", text, flags=re.IGNORECASE)

    def listen(self, chunks, seed=()) -> tuple[np.ndarray, str, float]:
        self.bus.publish(state="listening")
        parts, t0, stop = [c.astype(np.float32) / 32768 for c in seed], time.monotonic(), "eof"
        for i, c in enumerate(chunks, 1):
            parts.append(c.astype(np.float32) / 32768)
            if i % 3 == 0:   # check the end of speech every 240 ms, on the audio after the wake word only
                stop = self.endpointer.done(np.concatenate(parts[len(seed):])) or ""
                if stop:
                    break
        audio = np.concatenate(parts) if parts else np.zeros(RATE, np.float32)
        return audio, stop or "eof", round(time.monotonic() - t0, 2)

    def turn(self, chunks, seed=()):
        self.log("wake")
        audio, stop, listen_s = self.listen(chunks, seed)
        self.bus.publish(state="thinking")
        if stop == "no_speech":   # Whisper invents text on silence ("Thanks for watching!"): do not ask it
            text, language = "", self.last_language
        else:
            text, language = self.stt.transcribe(audio)
            text = self.strip_wake(text)
        self.last_language = language
        self.log("heard", text=text, language=language, seconds=round(len(audio) / RATE, 1), stop=stop)
        kind, out = self.answer(text, language)
        self.bus.publish(state="confirm" if kind == "blocked" else "error" if kind == "failed" else "speaking")
        self.speak(out, language)
        self.log("answered", kind=kind, language=language, text=out[:600])
        self.turns.append(Turn(text, language, kind, out, stop, listen_s))
        self.detector.reset()
        self.bus.publish(state="idle", level=0)

    def run(self, source):
        chunks = iter(source)
        recent = deque(maxlen=CONFIRM_CHUNKS)
        last_mode = "unset"
        for c in chunks:
            recent.append(c)
            mode = self.quiet()
            if mode != last_mode:
                self.bus.publish(state=mode or "idle")
                self.log("mode", quiet=mode or "no")
                last_mode = mode
            _, fired = self.detector.push(c)
            if not fired:
                continue
            self.stats["stage1"] += 1
            if mode:
                self.stats["ignored"] += 1
                self.log("wake_ignored", reason=mode)
                continue
            if not self.confirm(np.concatenate(recent).astype(np.float32) / 32768):
                self.stats["rejected"] += 1
                self.log("wake_rejected")
                continue
            self.stats["confirmed"] += 1
            seed = list(recent)[-SEED_CHUNKS:]
            recent.clear()
            self.turn(chunks, seed)


def wav_chunks(audio_f32: np.ndarray, rate: int, tail_s: float = 2.0):
    """Turn a clip into the 80 ms int16 chunks a microphone would deliver, plus trailing silence."""
    from scipy.signal import resample_poly

    if audio_f32.ndim > 1:
        audio_f32 = audio_f32.mean(1)
    if rate != RATE:
        audio_f32 = resample_poly(audio_f32, RATE, rate).astype(np.float32)
    audio_f32 = np.concatenate([audio_f32, np.zeros(int(tail_s * RATE), np.float32)])
    pcm = (np.clip(audio_f32, -1, 1) * 32767).astype(np.int16)
    for i in range(0, len(pcm) - CHUNK + 1, CHUNK):
        yield pcm[i:i + CHUNK]


class Microphone:
    """16 kHz mono from `arecord` (ALSA; PipeWire and PulseAudio provide it too)."""

    def __init__(self, device="default"):
        exe = shutil.which("arecord")
        if not exe:
            raise RuntimeError("arecord not found (install alsa-utils), or use --wav")
        self.p = subprocess.Popen([exe, "-q", "-D", device, "-f", "S16_LE", "-r", str(RATE), "-c", "1", "-t", "raw"],
                                  stdout=subprocess.PIPE, stdin=subprocess.DEVNULL)

    def __iter__(self):
        while True:
            data = self.p.stdout.read(CHUNK * 2)
            if len(data) < CHUNK * 2:
                return
            yield np.frombuffer(data, dtype=np.int16)

    def close(self):
        if self.p.poll() is None:
            self.p.terminate()
            try:
                self.p.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.p.kill()
                self.p.wait()
