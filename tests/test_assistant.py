"""The whole loop, with a WAV made at test time and fake models: no audio hardware, no model files.

The WAV is a script of tones: a 1 kHz beep stands for the wake word, 300 Hz for speech. Fakes
read the tones the way the real models read speech, so the loop's timing and decisions are real.
"""

import numpy as np
import soundfile as sf
from conftest import RATE, silence, tone
from test_vad import energy_probs

from ova.assistant import Assistant, wav_chunks
from ova.backends import EchoBackend
from ova.bus import StateBus
from ova.vad import Endpointer


def beep_strength(chunk16):
    x = chunk16.astype(np.float32) / 32768
    spec = np.abs(np.fft.rfft(x))
    k = int(1000 * len(x) / RATE)
    return spec[k - 2:k + 3].sum() / (spec.sum() + 1e-9)


class BeepDetector:
    def __init__(self):
        self.run = 0
        self.wait = 0

    def reset(self):
        self.run, self.wait = 0, 10

    def push(self, c):
        if self.wait:
            self.wait -= 1
            return 0.0, False
        self.run = self.run + 1 if beep_strength(c) > 0.5 else 0
        if self.run >= 3:
            self.reset()
            return 1.0, True
        return 0.0, False


class ScriptedSTT:
    def __init__(self, requests):
        self.requests = list(requests)

    def transcribe(self, audio):
        return self.requests.pop(0)


class SpyBackend(EchoBackend):
    def __init__(self):
        self.asked = []

    def ask(self, text, language):
        self.asked.append(text)
        return super().ask(text, language)


def make(requests, confirm=lambda a: True, quiet=lambda: None, backend=None):
    spoken, log = [], []
    a = Assistant(detector=BeepDetector(), confirm=confirm, endpointer=Endpointer(energy_probs),
                  stt=ScriptedSTT(requests), speak=lambda t, lang: spoken.append((lang, t)),
                  backend=backend or SpyBackend(), bus=StateBus(), log=lambda e, **d: log.append((e, d)),
                  quiet=quiet)
    return a, spoken, log


def script(tmp_path, turns):
    """[wake beep, speech, silence] per turn, written to and read back from a real WAV file."""
    parts = [silence(1.0)]
    for _ in range(turns):
        parts += [tone(1000, 0.5), silence(0.3), tone(300, 1.2), silence(1.5)]
    path = tmp_path / "script.wav"
    sf.write(path, np.concatenate(parts), RATE)
    audio, rate = sf.read(path, dtype="float32")
    return wav_chunks(audio, rate)


def test_two_turns_answer_in_the_language_spoken(tmp_path):
    a, spoken, _ = make([("What time is it?", "en"), ("¿Qué hora es?", "es")])
    a.run(script(tmp_path, 2))
    assert [t.kind for t in a.turns] == ["echo", "echo"]
    assert [lang for lang, _ in spoken] == ["en", "es"]
    assert spoken[1][1].startswith("Te escuché")
    assert all(t.stop == "end" for t in a.turns)
    assert a.bus.history == ["idle", "listening", "thinking", "speaking", "idle",
                             "listening", "thinking", "speaking", "idle"]


def test_blocked_request_never_reaches_the_backend(tmp_path):
    backend = SpyBackend()
    a, spoken, log = make([("Borra todas mis notas", "es"), ("Tell me a joke", "en")], backend=backend)
    a.run(script(tmp_path, 2))
    assert backend.asked == ["Tell me a joke"]
    assert a.turns[0].kind == "blocked" and "pantalla" in spoken[0][1]
    assert "confirm" in a.bus.history
    assert ("blocked", {"matched": "Borra"}) in log


def test_stage_two_rejection_means_no_listening(tmp_path):
    a, spoken, _ = make([], confirm=lambda audio: False)
    a.run(script(tmp_path, 2))
    assert a.turns == [] and spoken == []
    assert a.stats == {"stage1": 2, "confirmed": 0, "rejected": 2, "ignored": 0}
    assert "listening" not in a.bus.history


def test_muted_and_quiet_hours_ignore_the_wake_word(tmp_path):
    for mode in ("muted", "quiet"):
        a, spoken, _ = make([], quiet=lambda m=mode: m)
        a.run(script(tmp_path, 1))
        assert a.turns == [] and a.stats["ignored"] == 1
        assert a.bus.history == [mode]


def test_backend_failure_is_spoken_not_raised(tmp_path):
    class Down:
        name = "ollama"

        def ask(self, text, language):
            raise OSError("connection refused")

    a, spoken, log = make([("What is the weather?", "en")], backend=Down())
    a.run(script(tmp_path, 1))
    assert a.turns[0].kind == "failed" and spoken[0][1] == "I couldn't get an answer. I logged it."
    assert "error" in a.bus.history
    assert log[[e for e, _ in log].index("backend_failed")][1]["error"].startswith("OSError")


def test_empty_transcript_asks_again(tmp_path):
    a, spoken, _ = make([("", "es")])
    a.run(script(tmp_path, 1))
    assert a.turns[0].kind == "empty" and spoken[0][1] == "No te entendí. ¿Me lo repites?"


def test_silence_after_the_wake_word_is_not_transcribed(tmp_path):
    a, spoken, _ = make([])           # the fake STT would fail if it were asked
    parts = [silence(0.96), tone(1000, 0.24), silence(5.0)]   # the beep fills exactly 3 chunks
    a.run(wav_chunks(np.concatenate(parts), RATE))
    assert a.turns[0].stop == "no_speech" and a.turns[0].kind == "empty"


def test_wake_word_is_stripped_from_the_request(tmp_path):
    backend = SpyBackend()
    a, _, _ = make([("Oye, Lumo. Borra mis notas", "es"), ("Hey Lumo, what time is it?", "en")], backend=backend)
    a.wake_pattern = r"\blu ?m+(?:o|os|u|a|e|au|ao)\b"
    a.run(script(tmp_path, 2))
    assert a.turns[0].heard == "Borra mis notas" and a.turns[0].kind == "blocked"
    assert backend.asked == ["what time is it?"]
