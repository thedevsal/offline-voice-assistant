"""Two-stage wake word.

Stage 1: a small MLP head over speech embeddings, run on every 80 ms chunk. It must stay above
the threshold for several chunks in a row, then it sleeps for a cooldown.
Stage 2: the last ~2.5 s of audio are transcribed and must contain the wake word; most stage-1
false wakes die here, before anything is listened to.
"""

import re
from pathlib import Path

import numpy as np


class WakeHead:
    """A two-layer ReLU MLP stored as plain numpy arrays (no pickle, no sklearn needed to run)."""

    def __init__(self, layers, mean, scale):
        self.layers = layers
        self.mean = mean
        self.scale = scale

    @classmethod
    def train(cls, X, y, seed=7, hidden=(64, 32)):
        from sklearn.neural_network import MLPClassifier

        flat = X.reshape(len(X), -1).astype(np.float32)
        mean = flat.mean(0)
        scale = flat.std(0) + 1e-6
        z = (flat - mean) / scale
        reps = max(1, int(round((y == 0).sum() / max(1, (y == 1).sum()))))   # balance the classes
        idx = np.concatenate([np.arange(len(y))] + [np.where(y == 1)[0]] * (reps - 1))
        net = MLPClassifier(hidden_layer_sizes=hidden, alpha=1e-3, max_iter=300, early_stopping=True,
                            random_state=seed)
        net.fit(z[idx], y[idx])
        return cls(list(zip(net.coefs_, net.intercepts_, strict=True)), mean, scale)

    def prob(self, X) -> np.ndarray:
        h = (np.asarray(X).reshape(len(X), -1).astype(np.float32) - self.mean) / self.scale
        for i, (w, b) in enumerate(self.layers):
            h = h @ w + b
            if i < len(self.layers) - 1:
                h = np.maximum(h, 0)
        return (1 / (1 + np.exp(-h))).ravel()

    def save(self, path: Path):
        data = {"mean": self.mean, "scale": self.scale, "n": np.array(len(self.layers))}
        for i, (w, b) in enumerate(self.layers):
            data[f"w{i}"], data[f"b{i}"] = w, b
        np.savez(path, **data)

    @classmethod
    def load(cls, path: Path):
        d = np.load(path, allow_pickle=False)
        return cls([(d[f"w{i}"], d[f"b{i}"]) for i in range(int(d["n"]))], d["mean"], d["scale"])


class WakeDetector:
    """Stage 1. `windows` turns an 80 ms chunk into a feature window (or None while warming up)."""

    def __init__(self, head, windows, threshold=0.9, consecutive=4, cooldown_chunks=25):
        self.head = head
        self.windows = windows
        self.threshold = threshold
        self.consecutive = consecutive
        self.cooldown_chunks = cooldown_chunks
        self.wait = 0
        self.run = 0

    def reset(self):
        self.wait = self.cooldown_chunks
        self.run = 0

    def push(self, chunk16) -> tuple[float, bool]:
        w = self.windows(chunk16)
        if w is None:
            return 0.0, False
        p = float(self.head.prob(w[None])[0])
        if self.wait > 0:
            self.wait -= 1
            return p, False
        self.run = self.run + 1 if p >= self.threshold else 0
        if self.run >= self.consecutive:
            self.reset()
            return p, True
        return p, False


def confirm(transcripts: list[str], pattern: str) -> bool:
    """Stage 2: any transcript (one per language tried) contains the wake word."""
    rx = re.compile(pattern, re.IGNORECASE)
    return any(rx.search(t or "") for t in transcripts)
