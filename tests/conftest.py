import os
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
RATE = 16000


def tone(freq, seconds, amp=0.3):
    t = np.arange(int(seconds * RATE)) / RATE
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def silence(seconds):
    return np.zeros(int(seconds * RATE), np.float32)


@pytest.fixture
def models_dir():
    """Real model files, only when OVA_MODELS points at them (CI runs without)."""
    path = os.environ.get("OVA_MODELS")
    if not path or not (Path(path) / "features" / "embedding_model.onnx").exists():
        pytest.skip("set OVA_MODELS to a folder made by tools/fetch_models.py")
    return Path(path)
