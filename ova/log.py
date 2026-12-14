"""A readable JSONL log of what was heard and answered, with secrets and long numbers redacted."""

import datetime
import json
import threading
from pathlib import Path

from .safety import redact

_lock = threading.Lock()


class Log:
    def __init__(self, path: Path | None, echo: bool = True):
        self.path = Path(path) if path else None
        self.echo = echo

    def __call__(self, event: str, **data) -> dict:
        row = {"time": datetime.datetime.now().isoformat(timespec="seconds"), "event": event}
        row.update({k: redact(v) for k, v in data.items()})
        line = json.dumps(row, ensure_ascii=False)
        with _lock:
            if self.path:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
            if self.echo:
                print(line, flush=True)
        return row
