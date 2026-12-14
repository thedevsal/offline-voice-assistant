"""End of speech: stop listening once speech was heard and has been followed by enough silence."""

import numpy as np

RATE = 16000
FRAME = 512   # Silero VAD frame


def silero():
    """Silero VAD v6 as shipped inside faster-whisper (MIT). Returns a function audio -> per-frame prob."""
    from faster_whisper.vad import get_vad_model

    model = get_vad_model()

    def probs(audio_f32):
        n = len(audio_f32) - len(audio_f32) % FRAME
        if n <= 0:
            return np.zeros(0)
        return np.asarray(model(audio_f32[:n].astype(np.float32))).ravel()

    return probs


class Endpointer:
    def __init__(self, probs, end_silence_s=0.8, no_speech_s=4.0, max_s=15.0, threshold=0.5):
        self.probs = probs
        self.end_silence_s = end_silence_s
        self.no_speech_s = no_speech_s
        self.max_s = max_s
        self.threshold = threshold

    def status(self, audio_f32) -> tuple[bool, float]:
        """(speech heard?, seconds of silence at the end)."""
        p = self.probs(audio_f32)
        voiced = np.where(p >= self.threshold)[0]
        if len(voiced) == 0:
            return False, len(audio_f32) / RATE
        return True, (len(audio_f32) - (voiced[-1] + 1) * FRAME) / RATE

    def done(self, audio_f32) -> str | None:
        """None while listening; otherwise why it stopped: 'end', 'no_speech' or 'max'."""
        dur = len(audio_f32) / RATE
        if dur >= self.max_s:
            return "max"
        heard, silence = self.status(audio_f32)
        if heard and silence >= self.end_silence_s:
            return "end"
        if not heard and dur >= self.no_speech_s:
            return "no_speech"
        return None
