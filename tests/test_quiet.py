import datetime

from ova.quiet import in_window, quiet_state, set_muted

HOURS = {"enabled": True, "start": "23:30", "end": "07:00"}


def at(hhmm):
    h, m = map(int, hhmm.split(":"))
    return datetime.datetime(2026, 1, 1, h, m)


def test_window_wraps_midnight():
    assert in_window("23:45", "23:30", "07:00") and in_window("03:00", "23:30", "07:00")
    assert not in_window("07:00", "23:30", "07:00") and not in_window("12:00", "23:30", "07:00")
    assert in_window("13:00", "12:00", "14:00") and not in_window("14:00", "12:00", "14:00")
    assert not in_window("10:00", "10:00", "10:00")


def test_quiet_hours_and_mute(tmp_path):
    assert quiet_state(tmp_path, HOURS, at("02:00")) == "quiet"
    assert quiet_state(tmp_path, HOURS, at("12:00")) is None
    assert quiet_state(tmp_path, dict(HOURS, enabled=False), at("02:00")) is None
    set_muted(tmp_path, True)
    assert quiet_state(tmp_path, HOURS, at("12:00")) == "muted"
    set_muted(tmp_path, False)
    assert quiet_state(tmp_path, HOURS, at("12:00")) is None
