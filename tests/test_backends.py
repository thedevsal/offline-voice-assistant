import http.server
import json
import threading

import pytest

from ova.backends import EchoBackend, OllamaBackend


def test_echo_replies_in_the_language_spoken():
    assert EchoBackend().ask("What time is it?", "en").startswith("I heard: What time is it")
    assert EchoBackend().ask("¿Qué hora es?", "es").startswith("Te escuché: ¿Qué hora es")


@pytest.mark.parametrize("url", ["http://192.168.1.20:11434", "https://api.example.com", "http://0.0.0.0:11434"])
def test_ollama_must_be_local(url):
    with pytest.raises(ValueError):
        OllamaBackend("m", url)


@pytest.fixture
def fake_ollama():
    seen = []

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            return

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(body)
            out = json.dumps({"message": {"role": "assistant", "content": " Mañana hará sol. "}}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}", seen
    srv.shutdown()


def test_ollama_round_trip(fake_ollama):
    url, seen = fake_ollama
    assert OllamaBackend("qwen3:1.7b", url).ask("¿Cómo estará el clima?", "es") == "Mañana hará sol."
    assert seen[0]["model"] == "qwen3:1.7b" and seen[0]["stream"] is False
    assert "Spanish" in seen[0]["messages"][0]["content"]
    assert seen[0]["messages"][1]["content"] == "¿Cómo estará el clima?"


def test_ollama_down_raises_oserror():
    with pytest.raises(OSError):
        OllamaBackend("m", "http://127.0.0.1:9", timeout=2).ask("hi", "en")
