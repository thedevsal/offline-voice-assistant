"""Settings: built-in defaults, optionally overridden by a TOML file (see config.example.toml)."""

import copy
import tomllib
from pathlib import Path

DEFAULTS = {
    "models_dir": "models",
    "state_dir": "state",
    "wake": {
        "head": "models/wake/hey_lumo.npz",
        "threshold": 0.8,
        "consecutive": 4,
        "cooldown_s": 2.0,
        "confirm_pattern": r"\blu ?m+(?:o|os|u|a|e|au|ao)\b",
    },
    "listen": {"end_silence_s": 0.8, "no_speech_s": 4.0, "max_s": 15.0},
    "stt": {"model": "small", "languages": ["es", "en"], "threads": 4},
    "tts": {"voices": {"es": "ef_dora", "en": "af_heart"}, "speed": 1.0, "threads": 4},
    "backend": {"kind": "echo", "model": "qwen3:1.7b", "url": "http://127.0.0.1:11434"},
    "quiet_hours": {"enabled": True, "start": "23:30", "end": "07:00"},
    "orb": {"port": 8765, "theme": "ember"},
    "audio": {"input_device": "default", "output_device": "default"},
}


def merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if k not in out:
            raise KeyError(f"unknown setting {k!r}")
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out[k], dict) else v
    return out


def load(path: str | Path | None = None, root: Path | None = None) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        cfg = merge(cfg, tomllib.loads(Path(path).read_text(encoding="utf-8")))
    root = Path(root or Path.cwd())
    for key in ("models_dir", "state_dir"):
        cfg[key] = str((root / cfg[key]).resolve())
    cfg["wake"]["head"] = str((root / cfg["wake"]["head"]).resolve())
    return cfg
