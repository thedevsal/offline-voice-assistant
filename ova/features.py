"""Speech embeddings for the wake word: a log-mel spectrogram computed here (numpy) and Google's
speech-embedding model (ONNX).

The same function computes features for training clips and for the live stream, so the head
sees identical numbers in both. One embedding is produced for every 80 ms chunk of audio.
"""

from collections import deque
from pathlib import Path

import numpy as np

RATE = 16000
CHUNK = 1280          # 80 ms
CONTEXT = 16000       # each embedding looks at the last 1 s of audio (76 mel frames are used)
MEL_FRAMES = 76
WINDOW = 16           # the head sees the last 16 embeddings = 1.28 s

# Log-mel parameters, the same as openWakeWord's melspectrogram.onnx (read from its graph), which this
# replaces: n_fft 512, periodic Hann window of 400 samples centred in 512, hop 160, no padding, power 2,
# 32 Slaney mel bands (Slaney norm) from 60 to 3800 Hz, 10*log10(max(x, 1e-10)), floor 80 dB below the
# window's maximum, then x/10 + 2 as openWakeWord applies before the embedding model.
N_FFT = 512
HOP = 160
N_MELS = 32


def _hz_to_mel(f):
    f = np.asarray(f, dtype=np.float64)
    return np.where(f >= 1000.0, 15.0 + np.log(np.maximum(f, 1e-9) / 1000.0) * 27.0 / np.log(6.4), f * 3.0 / 200.0)


def _mel_to_hz(m):
    m = np.asarray(m, dtype=np.float64)
    return np.where(m >= 15.0, 1000.0 * np.exp((m - 15.0) * np.log(6.4) / 27.0), m * 200.0 / 3.0)


def _mel_filters(fmin=60.0, fmax=3800.0):
    fft = np.linspace(0.0, RATE / 2, N_FFT // 2 + 1)
    hz = _mel_to_hz(np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), N_MELS + 2))
    r = hz[:, None] - fft[None, :]
    d = np.diff(hz)
    w = np.maximum(0.0, np.minimum(-r[:-2] / d[:-1, None], r[2:] / d[1:, None]))
    return (w * (2.0 / (hz[2:] - hz[:-2]))[:, None]).T


HANN = np.zeros(N_FFT)
HANN[56:456] = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(400) / 400)
MEL_FILTERS = _mel_filters()


def log_mel(windows: np.ndarray) -> np.ndarray:
    """windows: (n, samples) float audio at int16 scale -> (n, frames, 32), already scaled by x/10 + 2.
    The 80 dB floor is taken per window, so a window gives the same numbers alone or next to others."""
    frames = np.lib.stride_tricks.sliding_window_view(np.asarray(windows, np.float64), N_FFT, axis=-1)[:, ::HOP]
    power = np.abs(np.fft.rfft(frames * HANN, axis=-1)) ** 2
    db = 10.0 * np.log10(np.maximum(power @ MEL_FILTERS, 1e-10))
    db = np.maximum(db, db.max(axis=(1, 2), keepdims=True) - 80.0)
    return (db / 10 + 2).astype(np.float32)


class Embedder:
    def __init__(self, model_dir: Path, threads: int = 2):
        import onnxruntime as rt

        opts = rt.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        cpu = ["CPUExecutionProvider"]
        self.emb = rt.InferenceSession(str(Path(model_dir) / "embedding_model.onnx"), opts, providers=cpu)

    def at_ends(self, audio16: np.ndarray, ends: list[int]) -> np.ndarray:
        """One 96-value embedding for each end position (a sample index on the 80 ms grid)."""
        x = np.asarray(audio16, dtype=np.int16).astype(np.float32)
        x = np.concatenate([np.zeros(CONTEXT, np.float32), x])
        mel = log_mel(np.stack([x[e:e + CONTEXT] for e in ends]))[:, -MEL_FRAMES:, :, None]
        return self.emb.run(None, {"input_1": mel})[0].reshape(len(ends), -1)

    def clip_window(self, audio16: np.ndarray) -> np.ndarray:
        """The last WINDOW embeddings of a clip, shape (WINDOW, 96): what the head sees at its end."""
        n = len(audio16) - len(audio16) % CHUNK
        ends = [n - CHUNK * i for i in range(WINDOW - 1, -1, -1)]
        return self.at_ends(audio16[:n], ends)

    def stream(self) -> "Stream":
        return Stream(self)


class Stream:
    """Feed 80 ms int16 chunks; returns the (WINDOW, 96) window once enough audio has arrived."""

    def __init__(self, embedder: Embedder):
        self.e = embedder
        self.audio = np.zeros(CONTEXT, np.int16)
        self.window = deque(maxlen=WINDOW)

    def reset(self):
        self.audio[:] = 0
        self.window.clear()

    def push(self, chunk16: np.ndarray):
        self.audio = np.concatenate([self.audio[len(chunk16):], chunk16.astype(np.int16)])
        self.window.append(self.e.at_ends(self.audio, [CONTEXT])[0])
        return np.stack(self.window) if len(self.window) == WINDOW else None
