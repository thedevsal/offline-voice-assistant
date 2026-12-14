"""Assistant state for the orb: an in-process bus plus a loopback HTTP server.

GET /orb     the orb page
GET /events  Server-Sent Events: {"state": ..., "level": ..., "theme": ...}
"""

import http.server
import json
import queue
import threading
from importlib import resources

STATES = ("idle", "listening", "thinking", "speaking", "confirm", "muted", "quiet", "error")


class StateBus:
    def __init__(self, theme="ember"):
        self.listeners: list[queue.Queue] = []
        self.last = {"state": "idle", "level": 0, "theme": theme}
        self.history: list[str] = []
        self.dropped = 0
        self.lock = threading.Lock()

    def publish(self, **event):
        if "state" in event:
            if event["state"] not in STATES:
                raise ValueError(f"unknown state {event['state']!r}")
            self.history.append(event["state"])
        with self.lock:
            self.last.update(event)
            for q in list(self.listeners):
                try:
                    q.put_nowait(dict(event))
                except queue.Full:
                    self.dropped += 1   # a stalled viewer misses frames; the next event resyncs it


def orb_html() -> bytes:
    return resources.files("ova").joinpath("orb.html").read_bytes()


def serve(bus: StateBus, port: int, host: str = "127.0.0.1", heartbeat_s: float = 15.0):
    if host not in ("127.0.0.1", "::1", "localhost"):
        raise ValueError("the state server only listens on loopback")
    page = orb_html()

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path in ("/", "/orb"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page)))
                self.send_header("Content-Security-Policy",
                                 "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                                 "connect-src 'self'")
                self.end_headers()
                self.wfile.write(page)
                return
            if path != "/events":
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            q = queue.Queue(maxsize=200)
            with bus.lock:
                bus.listeners.append(q)
                first = dict(bus.last)
            try:
                self.wfile.write(f"data: {json.dumps(first)}\n\n".encode())
                self.wfile.flush()
                while True:
                    try:
                        self.wfile.write(f"data: {json.dumps(q.get(timeout=heartbeat_s))}\n\n".encode())
                    except queue.Empty:
                        self.wfile.write(b": heartbeat\n\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return
            finally:
                with bus.lock:
                    bus.listeners.remove(q)

    srv = http.server.ThreadingHTTPServer((host, port), Handler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv
