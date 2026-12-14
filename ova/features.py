"""Speech embeddings for the wake word: a mel spectrogram model and a speech-embedding model (ONNX).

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


class Embedder:
    def __init__(self, model_dir: Path, threads: int = 2):
        import onnxruntime as rt

        opts = rt.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        cpu = ["CPUExecutionProvider"]
        self.mel = rt.InferenceSession(str(Path(model_dir) / "melspectrogram.onnx"), opts, providers=cpu)
        self.emb = rt.InferenceSession(str(Path(model_dir) / "embedding_model.onnx"), opts, providers=cpu)

    def at_ends(self, audio16: np.ndarray, ends: list[int]) -> np.ndarray:
        """One 96-value embedding for each end position (a sample index on the 80 ms grid)."""
        x = np.asarray(audio16, dtype=np.int16).astype(np.float32)
        x = np.concatenate([np.zeros(CONTEXT, np.float32), x])
        # One window at a time: the mel model clamps its dB range to the loudest value in the batch,
        # so batching windows together would change quiet windows and break train == live.
        mel = np.stack([self.mel.run(None, {"input": x[None, e:e + CONTEXT]})[0][0, 0, -MEL_FRAMES:] for e in ends])
        mel = (mel / 10 + 2)[..., None].astype(np.float32)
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
