"""Mute (a flag file the user toggles) and quiet hours (a daily window, may wrap midnight)."""

import datetime
from pathlib import Path


def mute_flag(state_dir: Path) -> Path:
    return Path(state_dir) / "MUTED"


def set_muted(state_dir: Path, on: bool):
    flag = mute_flag(state_dir)
    if on:
        flag.parent.mkdir(parents=True, exist_ok=True)
        flag.touch()
    else:
        flag.unlink(missing_ok=True)


def in_window(now: str, start: str, end: str) -> bool:
    """`now`, `start`, `end` as HH:MM. start == end means never."""
    if start <= end:
        return start <= now < end
    return now >= start or now < end


def quiet_state(state_dir: Path, quiet_hours: dict | None, now: datetime.datetime | None = None) -> str | None:
    """'muted', 'quiet' (inside quiet hours) or None. The wake word is ignored in both."""
    if mute_flag(state_dir).exists():
        return "muted"
    if quiet_hours and quiet_hours.get("enabled"):
        hhmm = (now or datetime.datetime.now()).strftime("%H:%M")
        if in_window(hhmm, quiet_hours["start"], quiet_hours["end"]):
            return "quiet"
    return None
