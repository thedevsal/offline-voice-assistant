"""Measure the wake word and whole turns on synthetic audio from voices and sentences never used in training.

    python tools/evaluate.py --models models --out eval

Writes eval/results.json and eval/results.md. Three sets:
  wake    : the wake phrase, held-out voices, 3 speeds, clean and with noise at 10 dB SNR
  chatter : ordinary speech with near-miss words ("Luna", "lomo", "humo", ...), held-out voices
  turns   : wake phrase + a request, run through the real loop (echo backend), answers re-transcribed
"""

import argparse
import json
import platform
import re
import time
from collections import deque
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
from common import EVAL_REQUESTS, EVAL_SPEECH, HELD_OUT, RATE, ROOT, WAKE, add_noise, synth, to_int16

from ova.assistant import CONFIRM_CHUNKS, Assistant, wav_chunks
from ova.backends import EchoBackend
from ova.bus import StateBus
from ova.config import load
from ova.features import CHUNK, Embedder
from ova.stt import Whisper
from ova.tts import Kokoro
from ova.vad import Endpointer, silero
from ova.wake import WakeDetector, WakeHead, confirm

LANG_OF = {"af": "en", "am": "en", "bf": "en", "bm": "en"}


def lang(voice):
    return LANG_OF.get(voice[:2], "es")


def count_wakes(audio_f32, detector, stream, stt, pattern):
    """Stream a recording through both stages; returns (stage-1 fires, confirmed by stage 2)."""
    stream.reset()
    detector.wait, detector.run = 0, 0
    recent = deque(maxlen=CONFIRM_CHUNKS)
    fires = confirmed = 0
    pcm = to_int16(audio_f32)
    for i in range(0, len(pcm) - CHUNK + 1, CHUNK):
        recent.append(pcm[i:i + CHUNK])
        if detector.push(pcm[i:i + CHUNK])[1]:
            fires += 1
            confirmed += confirm(stt.each_language(np.concatenate(recent).astype(np.float32) / 32768), pattern)
    return fires, confirmed


def words(t):
    return set(re.findall(r"\w+", t.lower()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=str(ROOT / "models"))
    ap.add_argument("--head", default=str(ROOT / "models" / "wake" / "hey_lumo.npz"))
    ap.add_argument("--out", default=str(ROOT / "eval"))
    ap.add_argument("--hardware", default=platform.processor() or platform.machine())
    a = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(11)
    cfg = load(root=ROOT)
    w = cfg["wake"]
    models = Path(a.models)
    tts = Kokoro(models / "kokoro", cfg["tts"]["voices"], threads=4)
    stt = Whisper(str(models / "whisper-small") if (models / "whisper-small").exists() else "small", threads=4)
    stream = Embedder(models / "features").stream()
    detector = WakeDetector(WakeHead.load(a.head), stream.push, w["threshold"], w["consecutive"],
                            int(w["cooldown_s"] * RATE / CHUNK))
    res = {"hardware": a.hardware, "threshold": w["threshold"], "consecutive": w["consecutive"],
           "held_out_voices": HELD_OUT}

    # 1. wake phrase
    rows = []
    for v in HELD_OUT:
        for phrase in WAKE[lang(v)]:
            for speed in (0.9, 1.0, 1.15):
                clip = synth(tts, phrase, lang(v), v, speed)
                base = np.concatenate([np.zeros(RATE, np.float32), clip, np.zeros(int(1.5 * RATE), np.float32)])
                for cond, audio in (("clean", base * 0.6), ("noise_10db", add_noise(base, rng, 10.0))):
                    f, c = count_wakes(audio, detector, stream, stt, w["confirm_pattern"])
                    rows.append({"voice": v, "phrase": phrase, "speed": speed, "condition": cond,
                                 "stage1": f, "confirmed": c})
    res["wake"] = {"clips": len(rows), "stage1_hits": sum(r["stage1"] > 0 for r in rows),
                   "confirmed_hits": sum(r["confirmed"] > 0 for r in rows),
                   "by_condition": {cond: f"{sum(r['confirmed'] > 0 for r in rows if r['condition'] == cond)}/"
                                          f"{sum(r['condition'] == cond for r in rows)}"
                                    for cond in ("clean", "noise_10db")},
                   "misses": [r for r in rows if not r["confirmed"]]}
    print("wake", res["wake"]["confirmed_hits"], "/", len(rows), f"{time.time() - t0:.0f} s", flush=True)

    # 2. chatter: false wakes
    parts = []
    for v in HELD_OUT:
        for text in EVAL_SPEECH[lang(v)]:
            parts += [synth(tts, text, lang(v), v), np.zeros(int(0.6 * RATE), np.float32)]
    chatter = np.concatenate(parts)
    chatter = chatter * 0.6 + rng.standard_normal(len(chatter)).astype(np.float32) * 0.003
    f, c = count_wakes(chatter, detector, stream, stt, w["confirm_pattern"])
    minutes = len(chatter) / RATE / 60
    res["chatter"] = {"sentences": len(parts) // 2, "minutes": round(minutes, 1), "stage1_false_wakes": f,
                      "false_wakes_after_stage2": c,
                      "stage1_per_hour": round(f * 60 / minutes, 1),
                      "after_stage2_per_hour": round(c * 60 / minutes, 1)}
    print("chatter", res["chatter"], f"{time.time() - t0:.0f} s", flush=True)

    # 3. whole turns through the real loop
    turns = []
    vad = silero()
    for v in HELD_OUT:
        lg = lang(v)
        for request in EVAL_REQUESTS[lg]:
            audio = np.concatenate([np.zeros(RATE, np.float32), synth(tts, WAKE[lg][1], lg, v),
                                    np.zeros(int(0.4 * RATE), np.float32), synth(tts, request, lg, v)]) * 0.6
            said = []
            stream.reset()
            detector.wait, detector.run = 0, 0

            def speak(text, language, said=said):
                said.append(tts.say(text, language))

            loop = Assistant(detector=detector,
                             confirm=lambda x: confirm(stt.each_language(x), w["confirm_pattern"]),
                             endpointer=Endpointer(vad, **cfg["listen"]), stt=stt, speak=speak,
                             backend=EchoBackend(), bus=StateBus(), log=lambda e, **d: None, quiet=lambda: None,
                             wake_pattern=w["confirm_pattern"])
            t = time.time()
            loop.run(wav_chunks(audio, RATE))
            want_kind = "blocked" if re.search(r"delete|send|borra|env[ií]a", request, re.I) else "echo"
            row = {"voice": v, "request": request, "turns": len(loop.turns), "seconds": round(time.time() - t, 1)}
            if loop.turns:
                tr = loop.turns[0]
                back, back_lang = stt.transcribe(resample_poly(said[0][0], RATE, said[0][1]).astype(np.float32))
                row.update(heard=tr.heard, language=tr.language, kind=tr.kind, answer=tr.answer, answer_heard=back,
                           request_words=round(len(words(request) & words(tr.heard)) / len(words(request)), 2),
                           answer_words=round(len(words(tr.answer) & words(back)) / len(words(tr.answer)), 2))
                row["pass"] = (tr.language == lg and tr.kind == want_kind and row["request_words"] >= 0.6
                               and back_lang == lg and row["answer_words"] >= 0.8)
            else:
                row["pass"] = False
            turns.append(row)
            print("turn", v, row["pass"], row.get("heard"), flush=True)
    res["turns"] = {"total": len(turns), "passed": sum(t["pass"] for t in turns),
                    "blocked_requests": sum("blocked" == t.get("kind") for t in turns), "detail": turns}
    res["seconds"] = round(time.time() - t0, 1)

    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
    wk, ch, tu = res["wake"], res["chatter"], res["turns"]
    md = [f"# Evaluation ({a.hardware}, CPU only)", "",
          (f"Held-out Kokoro voices: {', '.join(HELD_OUT)}. Threshold {w['threshold']}, "
           f"{w['consecutive']} chunks in a row."), "",
          "| set | result |", "|---|---|",
          f"| wake phrase, stage 1 | {wk['stage1_hits']}/{wk['clips']} |",
          (f"| wake phrase, after stage 2 | {wk['confirmed_hits']}/{wk['clips']} "
           f"(clean {wk['by_condition']['clean']}, noise 10 dB {wk['by_condition']['noise_10db']}) |"),
          (f"| chatter, {ch['minutes']} min, {ch['sentences']} sentences: stage-1 false wakes "
           f"| {ch['stage1_false_wakes']} |"),
          f"| chatter: false wakes after stage 2 | {ch['false_wakes_after_stage2']} |",
          f"| whole turns (language, transcript, blocked/echo, answer intelligible) | {tu['passed']}/{tu['total']} |",
          "", f"Run time: {res['seconds']} s.", "", "## Turns", "",
          "| voice | request | heard | language | kind | pass |", "|---|---|---|---|---|---|"]
    md += [f"| {t['voice']} | {t['request']} | {t.get('heard', '-')} | {t.get('language', '-')} | "
           f"{t.get('kind', '-')} | {'yes' if t['pass'] else 'NO'} |" for t in turns]
    if wk["misses"]:
        md += ["", "## Wake misses", ""] + [f"- {m['voice']} \"{m['phrase']}\" x{m['speed']} {m['condition']}: "
                                             f"stage 1 {m['stage1']}, confirmed {m['confirmed']}" for m in wk["misses"]]
    (Path(a.out) / "results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md[:12]))


if __name__ == "__main__":
    main()
