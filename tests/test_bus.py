import http.client
import json
import socket

import pytest

from ova.bus import StateBus, serve


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def read_event(resp):
    while True:
        line = resp.fp.readline().decode()
        if line.startswith("data: "):
            return json.loads(line[6:])


def test_sse_sends_current_state_then_updates():
    bus = StateBus(theme="frost")
    bus.publish(state="muted")
    port = free_port()
    srv = serve(bus, port)
    try:
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        c.request("GET", "/events")
        r = c.getresponse()
        assert r.status == 200 and r.getheader("Content-Type") == "text/event-stream"
        assert read_event(r) == {"state": "muted", "level": 0, "theme": "frost"}
        bus.publish(state="listening")
        assert read_event(r) == {"state": "listening"}
        bus.publish(level=0.5)
        assert read_event(r) == {"level": 0.5}
        c.close()
    finally:
        srv.shutdown()


def test_orb_page_is_served_with_a_strict_policy():
    port = free_port()
    srv = serve(StateBus(), port)
    try:
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        c.request("GET", "/orb?mode=demo")
        r = c.getresponse()
        body = r.read().decode()
        assert r.status == 200 and "<canvas" in body
        assert "connect-src 'self'" in r.getheader("Content-Security-Policy")
        c.request("GET", "/nothing")
        assert c.getresponse().status == 404
    finally:
        srv.shutdown()


def test_rejects_unknown_states_and_public_hosts():
    with pytest.raises(ValueError):
        StateBus().publish(state="dancing")
    with pytest.raises(ValueError):
        serve(StateBus(), free_port(), host="0.0.0.0")
