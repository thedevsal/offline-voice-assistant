"""Kokoro-82M speech (kokoro-onnx, MIT; model weights Apache-2.0).

kokoro-onnx turns text into phonemes with espeak-ng through phonemizer, both GPL-3.0. They are
not part of this repository: the `tts` extra installs them on the user's machine.
"""

from pathlib import Path

import numpy as np

KOKORO_LANG = {"es": "es", "en": "en-us"}


class Kokoro:
    def __init__(self, model_dir: Path, voices: dict, speed: float = 1.0, threads: int = 4):
        import onnxruntime as rt
        from kokoro_onnx import Kokoro as _Kokoro

        opts = rt.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        sess = rt.InferenceSession(str(Path(model_dir) / "kokoro-v1.0.int8.onnx"), opts,
                                   providers=["CPUExecutionProvider"])
        self.k = _Kokoro.from_session(sess, str(Path(model_dir) / "voices-v1.0.bin"))
        self.voices = voices
        self.speed = speed

    def voice_names(self) -> list[str]:
        return list(self.k.get_voices())

    def say(self, text: str, language: str, voice: str | None = None, speed: float | None = None):
        """(float32 audio, sample rate) in the language that was spoken to us."""
        language = "en" if language == "en" else "es"
        style = self.k.get_voice_style(voice or self.voices[language])
        audio, rate = self.k.create(text, voice=style, speed=speed or self.speed, lang=KOKORO_LANG[language])
        return audio.astype(np.float32), rate
