import numpy as np
from conftest import RATE, silence, tone

from ova.vad import FRAME, Endpointer


def energy_probs(audio):
    """A stand-in for Silero: loud frames count as speech."""
    n = len(audio) - len(audio) % FRAME
    frames = audio[:n].reshape(-1, FRAME)
    return (np.sqrt((frames ** 2).mean(1)) > 0.05).astype(float)


def test_stops_after_speech_then_silence():
    ep = Endpointer(energy_probs, end_silence_s=0.8)
    audio = np.concatenate([tone(220, 1.0), silence(0.5)])
    assert ep.done(audio) is None
    assert ep.done(np.concatenate([audio, silence(0.4)])) == "end"


def test_gives_up_when_nobody_speaks():
    ep = Endpointer(energy_probs, no_speech_s=4.0)
    assert ep.done(silence(3.9)) is None
    assert ep.done(silence(4.0)) == "no_speech"


def test_hard_limit():
    ep = Endpointer(energy_probs, max_s=5.0)
    assert ep.done(tone(220, 5.0)) == "max"


def test_status_measures_trailing_silence():
    heard, trailing = Endpointer(energy_probs).status(np.concatenate([tone(300, 0.5), silence(1.0)]))
    assert heard and abs(trailing - 1.0) < 2 * FRAME / RATE
