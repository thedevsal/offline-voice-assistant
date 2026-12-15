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


def test_log_mel_shape_and_band():
    """CI check without model files: a 1 kHz tone lands in the mel band that holds 1 kHz."""
    from ova.features import MEL_FILTERS, log_mel

    t = np.arange(16000) / 16000
    mel = log_mel((np.sin(2 * np.pi * 1000 * t) * 8000)[None])
    assert mel.shape == (1, 97, 32)
    assert mel[0].mean(0).argmax() == MEL_FILTERS[32].argmax()


def test_log_mel_matches_openwakeword_onnx(models_dir):
    """Only when the old openWakeWord melspectrogram.onnx sits in OVA_MODELS/features (no longer fetched)."""
    import onnxruntime as rt
    import pytest

    from ova.features import log_mel

    old = models_dir / "features" / "melspectrogram.onnx"
    if not old.exists():
        pytest.skip("no melspectrogram.onnx to compare against")
    s = rt.InferenceSession(str(old), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(2)
    for amp in (30, 3000, 20000):
        x = (rng.standard_normal((1, 16000)) * amp).astype(np.float32)
        ref = s.run(None, {"input": x})[0][0, 0] / 10 + 2
        assert np.abs(log_mel(x)[0] - ref).max() < 1e-4
