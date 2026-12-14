import pytest

from ova.config import load


def test_defaults_and_override(tmp_path):
    f = tmp_path / "c.toml"
    f.write_text('[backend]\nkind = "ollama"\n[quiet_hours]\nenabled = false\n')
    cfg = load(f, root=tmp_path)
    assert cfg["backend"]["kind"] == "ollama" and cfg["backend"]["url"].startswith("http://127.0.0.1")
    assert cfg["quiet_hours"] == {"enabled": False, "start": "23:30", "end": "07:00"}
    assert cfg["wake"]["head"].startswith(str(tmp_path))


def test_unknown_setting_is_an_error(tmp_path):
    f = tmp_path / "c.toml"
    f.write_text("[wake]\ntreshold = 0.5\n")
    with pytest.raises(KeyError):
        load(f)
