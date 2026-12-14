"""Runs only with the real feature models (OVA_MODELS): training windows must equal live windows."""

import numpy as np

from ova.features import CHUNK, Embedder


def test_stream_equals_clip(models_dir):
    rng = np.random.default_rng(1)
    audio = np.concatenate([np.zeros(16000, np.int16), (rng.standard_normal(30000) * 3000).astype(np.int16)])
    e = Embedder(models_dir / "features")
    clip = e.clip_window(audio)
    s = e.stream()
    n = len(audio) - len(audio) % CHUNK
    for i in range(0, n, CHUNK):
        live = s.push(audio[i:i + CHUNK])
    assert np.array_equal(clip, live)
