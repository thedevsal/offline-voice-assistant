import numpy as np

from ova.config import load
from ova.wake import WakeDetector, WakeHead, confirm


def separable(n=400, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 16, 96)).astype(np.float32)
    y = (rng.random(n) < 0.3).astype(float)
    X[y == 1, :, :8] += 3.0
    return X, y


def test_head_learns_and_round_trips(tmp_path):
    X, y = separable()
    head = WakeHead.train(X, y)
    p = head.prob(X)
    assert ((p >= 0.5) == (y == 1)).mean() > 0.95
    head.save(tmp_path / "h.npz")
    again = WakeHead.load(tmp_path / "h.npz")
    assert np.allclose(again.prob(X), p)


class FixedHead:
    def __init__(self, probs):
        self.probs = iter(probs)

    def prob(self, X):
        return np.array([next(self.probs)])


def run(probs, **kw):
    det = WakeDetector(FixedHead(probs), lambda c: np.zeros((16, 96)), **kw)
    return [det.push(None)[1] for _ in probs]


def test_needs_consecutive_chunks_above_threshold():
    assert not any(run([0.95, 0.95, 0.95, 0.1, 0.95, 0.95, 0.95], threshold=0.9, consecutive=4))
    assert run([0.95] * 4, threshold=0.9, consecutive=4) == [False, False, False, True]


def test_cooldown_after_firing():
    fired = run([0.99] * 12, threshold=0.9, consecutive=2, cooldown_chunks=5)
    assert [i for i, f in enumerate(fired) if f] == [1, 8]


def test_warm_up_returns_nothing():
    det = WakeDetector(FixedHead([0.99]), lambda c: None)
    assert det.push(None) == (0.0, False)


def test_stage_two_confirms_in_either_language():
    pattern = load()["wake"]["confirm_pattern"]
    assert confirm(["Oye, Lumo.", "Hey, Lumo"], pattern)
    assert confirm(["Oye luma.", "Hey, Lumau!"], pattern) and confirm(["Hey, Lumos."], pattern)
    assert confirm(["", "Hey Lumo!"], pattern)
    assert not confirm(["Oye, lomo.", "Hey, lomo."], pattern)
    assert not confirm(["Hey Luna", "Oye, humo"], pattern)
    assert not confirm(["Luminous paint"], pattern)
