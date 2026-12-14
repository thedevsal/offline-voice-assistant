"""Where a request goes after the safety check. Default: echo (nothing leaves the process)."""

import ipaddress
import json
import urllib.parse
import urllib.request

from .replies import reply

LANGUAGE_NAME = {"es": "Spanish", "en": "English"}


class EchoBackend:
    name = "echo"

    def ask(self, text: str, language: str) -> str:
        return reply("echo", language, text=text.rstrip(".?!"))


class OllamaBackend:
    """A local Ollama server. Only loopback addresses are accepted: the assistant stays offline."""

    name = "ollama"

    def __init__(self, model: str, url: str = "http://127.0.0.1:11434", timeout: float = 60.0):
        host = urllib.parse.urlparse(url).hostname or ""
        try:
            local = host == "localhost" or ipaddress.ip_address(host).is_loopback
        except ValueError:
            local = False
        if not local:
            raise ValueError(f"backend url must be a loopback address, got {url!r}")
        self.model = model
        self.url = url.rstrip("/")
        self.timeout = timeout

    def ask(self, text: str, language: str) -> str:
        system = (f"You are a voice assistant. Answer in {LANGUAGE_NAME.get(language, 'Spanish')}, "
                  "in at most three short spoken sentences, with no lists and no markdown.")
        body = {"model": self.model, "stream": False, "think": False, "options": {"temperature": 0.3},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": text}]}
        req = urllib.request.Request(self.url + "/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:   # noqa: S310 (loopback only, checked above)
            answer = json.loads(r.read())["message"]["content"].strip()
        if not answer:
            raise ValueError("empty answer from the backend")
        return answer
