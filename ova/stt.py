"""faster-whisper (MIT) speech recognition, limited to the configured languages."""


class Whisper:
    def __init__(self, model="small", languages=("es", "en"), threads=4):
        from faster_whisper import WhisperModel

        self.languages = list(languages)
        self.m = WhisperModel(model, device="cpu", compute_type="int8", cpu_threads=threads)

    def _run(self, audio, language):
        segs, _ = self.m.transcribe(audio, language=language, beam_size=1, vad_filter=False,
                                    condition_on_previous_text=False, without_timestamps=True)
        return " ".join(s.text.strip() for s in segs).strip()

    def each_language(self, audio) -> list[str]:
        """One transcript per language: the wake word check tries all of them."""
        return [self._run(audio, lang) for lang in self.languages]

    def transcribe(self, audio) -> tuple[str, str]:
        """(text, language), the language chosen among the configured ones only."""
        _, _, ranked = self.m.detect_language(audio)
        allowed = [(lang, p) for lang, p in ranked if lang in self.languages]
        language = max(allowed, key=lambda x: x[1])[0] if allowed else self.languages[0]
        return self._run(audio, language), language
