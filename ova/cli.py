"""ova: offline voice assistant.

  ova run [--wav FILE] [--out DIR]   listen (microphone, or a WAV file for testing)
  ova mute on|off|status             manual mute
  ova orb                            serve the orb with demo controls
"""

import argparse
import json
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import quiet
from .bus import StateBus, serve
from .config import load
from .log import Log


def levels(audio, rate, step_s=0.08):
    step = int(rate * step_s)
    for i in range(0, len(audio), step):
        yield round(float(min(1.0, np.sqrt(np.mean(audio[i:i + step] ** 2)) * 6)), 3)


def make_speaker(tts, bus, out_dir, device):
    import soundfile as sf

    count = [0]

    def speak(text, language):
        audio, rate = tts.say(text, language)
        if out_dir:
            path = Path(out_dir) / f"answer_{count[0]:02d}.wav"
            path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(path, audio, rate)
            count[0] += 1
            for lv in levels(audio, rate):
                bus.publish(level=lv)
            return str(path)
        player = shutil.which("pw-play") or shutil.which("aplay")
        if not player:
            raise RuntimeError("no audio player found (pw-play or aplay); use --out DIR")
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            sf.write(f.name, audio, rate)
        args = [player, f.name] if player.endswith("pw-play") else [player, "-q", "-D", device, f.name]
        p = subprocess.Popen(args, stdin=subprocess.DEVNULL)
        for lv in levels(audio, rate):
            if p.poll() is not None:
                break
            bus.publish(level=lv)
            time.sleep(0.08)
        p.wait()
        Path(f.name).unlink(missing_ok=True)
        return None

    return speak


def build(cfg, bus, log, out_dir=None):
    from .backends import EchoBackend, OllamaBackend
    from .features import CHUNK, RATE, Embedder
    from .stt import Whisper
    from .tts import Kokoro
    from .vad import Endpointer, silero
    from .wake import WakeDetector, WakeHead, confirm

    models = Path(cfg["models_dir"])
    w = cfg["wake"]
    stream = Embedder(models / "features").stream()
    detector = WakeDetector(WakeHead.load(w["head"]), stream.push, w["threshold"], w["consecutive"],
                            int(w["cooldown_s"] * RATE / CHUNK))
    whisper_dir = models / "whisper-small"
    stt = Whisper(str(whisper_dir) if whisper_dir.exists() else cfg["stt"]["model"],
                  cfg["stt"]["languages"], cfg["stt"]["threads"])
    tts = Kokoro(models / "kokoro", cfg["tts"]["voices"], cfg["tts"]["speed"], cfg["tts"]["threads"])
    b = cfg["backend"]
    backend = OllamaBackend(b["model"], b["url"]) if b["kind"] == "ollama" else EchoBackend()
    from .assistant import Assistant

    return Assistant(
        detector=detector,
        confirm=lambda audio: confirm(stt.each_language(audio), w["confirm_pattern"]),
        endpointer=Endpointer(silero(), **cfg["listen"]),
        stt=stt,
        speak=make_speaker(tts, bus, out_dir, cfg["audio"]["output_device"]),
        backend=backend,
        bus=bus,
        log=log,
        quiet=lambda: quiet.quiet_state(Path(cfg["state_dir"]), cfg["quiet_hours"]),
        wake_pattern=w["confirm_pattern"],
    )


def cmd_run(a):
    cfg = load(a.config)
    bus = StateBus(cfg["orb"]["theme"])
    log = Log(Path(cfg["state_dir"]) / "assistant.jsonl")
    srv = None
    if not a.no_orb:
        port = cfg["orb"]["port"]
        srv = serve(bus, port)
        log("orb_ready", url=f"http://127.0.0.1:{port}/orb?source=/events&bg=transparent")
    assistant = build(cfg, bus, log, a.out)
    if a.wav:
        import soundfile as sf

        from .assistant import wav_chunks

        audio, rate = sf.read(a.wav, dtype="float32", always_2d=False)
        source, mic = wav_chunks(audio, rate), None
    else:
        from .assistant import Microphone

        mic = Microphone(cfg["audio"]["input_device"])
        source = mic

    def stop(*_):
        if mic:
            mic.close()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    log("start", source="wav" if a.wav else "microphone", backend=cfg["backend"]["kind"])
    try:
        assistant.run(source)
    finally:
        stop()
        if srv:
            srv.shutdown()
        log("end", turns=len(assistant.turns), **assistant.stats)
        if a.summary:
            Path(a.summary).write_text(json.dumps({"stats": assistant.stats, "states": bus.history,
                                                   "turns": [asdict(t) for t in assistant.turns]},
                                                  ensure_ascii=False, indent=1))
    return 0


def cmd_mute(a):
    state_dir = Path(load(a.config)["state_dir"])
    if a.action != "status":
        quiet.set_muted(state_dir, a.action == "on")
    print("muted" if quiet.mute_flag(state_dir).exists() else "not muted")
    return 0


def cmd_orb(a):
    cfg = load(a.config)
    port = a.port or cfg["orb"]["port"]
    srv = serve(StateBus(cfg["orb"]["theme"]), port)
    print(f"orb demo: http://127.0.0.1:{port}/orb?mode=demo  (Ctrl+C to stop)", flush=True)
    try:
        signal.sigwait({signal.SIGINT, signal.SIGTERM})
    finally:
        srv.shutdown()
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ova", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="TOML file overriding the defaults")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="listen and answer")
    r.add_argument("--wav", help="read this file instead of the microphone")
    r.add_argument("--out", help="save answers as WAV files in this folder instead of playing them")
    r.add_argument("--summary", help="write the turns and states as JSON")
    r.add_argument("--no-orb", action="store_true", help="do not start the orb server")
    m = sub.add_parser("mute", help="manual mute")
    m.add_argument("action", choices=["on", "off", "status"])
    o = sub.add_parser("orb", help="serve the orb with demo controls")
    o.add_argument("--port", type=int)
    a = ap.parse_args(argv)
    if a.cmd == "orb":
        signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT, signal.SIGTERM})
    return {"run": cmd_run, "mute": cmd_mute, "orb": cmd_orb}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
