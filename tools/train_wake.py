"""Train the stage-1 wake-word head on synthetic Kokoro voices only.

    python tools/train_wake.py                              # synthetic voices only
    python tools/train_wake.py --extra-positives my_clips/  # plus your own recordings (see README)

Voices are split three ways. Evaluation voices (common.HELD_OUT) are never synthesised here: only
tools/evaluate.py uses them. Validation voices pick the operating point (threshold, chunks in a row)
with a head trained without them; then the final head is trained on training + validation voices.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from common import (HELD_OUT, RATE, ROOT, TRAIN_HARD, TRAIN_SPEECH, VALIDATION, WAKE, add_noise, noise, synth,
                    to_int16, voice_split)

from ova.features import CHUNK, WINDOW, Embedder
from ova.tts import Kokoro
from ova.wake import WakeHead

CLIP = int(2.0 * RATE)


def place(audio, rng):
    """Put a clip at the end of a 2 s window, 0-0.35 s before its end (stage 1 must hold for 4 chunks)."""
    tail = int(rng.uniform(0.0, 0.35) * RATE)
    audio = audio[-(CLIP - tail):]
    return np.concatenate([np.zeros(CLIP - tail - len(audio), np.float32), audio, np.zeros(tail, np.float32)])


def detector_grid(emb, head, positives, negatives, rng):
    """Stage 1 as it runs live (streamed, N chunks in a row), on the validation voices, for several settings."""
    def stream_probs(audio):
        st = emb.stream()
        pcm = to_int16(audio)
        return [head.prob(w[None])[0] if (w := st.push(pcm[i:i + CHUNK])) is not None else 0.0
                for i in range(0, len(pcm) - CHUNK + 1, CHUNK)]

    def fires(probs, th, n):
        run, wait, count = 0, 0, 0
        for p in probs:
            if wait:
                wait -= 1
                continue
            run = run + 1 if p >= th else 0
            if run >= n:
                count, run, wait = count + 1, 0, 25
        return count

    pad = np.zeros(RATE, np.float32)
    pos = [stream_probs(np.concatenate([pad, au * 0.6, pad])) for au in positives]
    talk = np.concatenate([x for au in negatives for x in (au, np.zeros(int(0.6 * RATE), np.float32))])
    neg = stream_probs(add_noise(talk, rng, 25))
    grid = []
    for th in (0.5, 0.6, 0.7, 0.8, 0.9):
        for n in (2, 3, 4):
            grid.append({"threshold": th, "consecutive": n, "hits": sum(fires(p, th, n) > 0 for p in pos),
                         "of": len(pos), "false_fires": fires(neg, th, n),
                         "negative_minutes": round(len(talk) / RATE / 60, 1)})
    return grid


def pick(grid):
    """Operating point: hits within one of the best, then the fewest stage-1 false fires (stage 2 removes most)."""
    top = max(g["hits"] for g in grid)
    best = min((g for g in grid if g["hits"] >= top - 1), key=lambda g: (g["false_fires"], -g["hits"]))
    return {"threshold": best["threshold"], "consecutive": best["consecutive"], "rule": pick.__doc__.strip()}


def load_wavs(folder):
    import soundfile as sf
    from scipy.signal import resample_poly

    clips = []
    for path in sorted(Path(folder).glob("*.wav")):
        a, r = sf.read(path, dtype="float32", always_2d=False)
        a = a.mean(1) if a.ndim > 1 else a
        clips.append(resample_poly(a, RATE, r).astype(np.float32) if r != RATE else a)
    if not clips:
        raise SystemExit(f"no .wav files in {folder}")
    return clips


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=str(ROOT / "models"))
    ap.add_argument("--out", default=str(ROOT / "models" / "wake" / "hey_lumo.npz"))
    ap.add_argument("--extra-positives", help="folder of your own WAV clips saying the wake word")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    models = Path(a.models)
    tts = Kokoro(models / "kokoro", {"es": "ef_dora", "en": "af_heart"}, threads=4)
    emb = Embedder(models / "features", threads=2)
    voices = voice_split(tts.voice_names())   # the evaluation voices (HELD_OUT) are never synthesised here

    pos, neg = [], []   # (voice, audio)
    for lang in ("en", "es"):
        for v in voices[lang]:
            for phrase in WAKE[lang]:
                for speed in (0.85, 1.0, 1.2):
                    pos.append((v, synth(tts, phrase, lang, v, speed)))
            for text in TRAIN_SPEECH[lang] + TRAIN_HARD[lang]:
                neg.append((v, synth(tts, text, lang, v)))
    user = load_wavs(a.extra_positives) if a.extra_positives else []
    pos += [("user", c) for c in user for _ in range(4)]
    print(f"synthesised {len(pos)} positive and {len(neg)} negative clips in {time.time() - t0:.0f} s", flush=True)

    def positive_windows():
        x, who = [], []
        for v, au in pos:
            for copy in range(3):
                clip = place(au, rng)
                x.append(emb.clip_window(to_int16(clip if copy == 0 else add_noise(clip, rng, rng.uniform(5, 30)))))
                who.append(v)
        return np.stack(x), who

    def negative_windows():
        x, who = [], []
        for v, au in neg:
            seg = np.concatenate([np.zeros(int(0.3 * RATE), np.float32), au, np.zeros(int(0.5 * RATE), np.float32)])
            seg = to_int16(add_noise(seg, rng, rng.uniform(5, 30)))
            feats = emb.at_ends(seg, list(range(CHUNK, len(seg) - len(seg) % CHUNK + 1, CHUNK)))
            starts = range(0, len(feats) - WINDOW + 1, 2)   # every window position, 160 ms apart
            x += [feats[i:i + WINDOW] for i in starts]
            who += [v] * len(starts)
        return np.stack(x), who

    def noise_windows(n):
        return np.stack([emb.clip_window(to_int16(noise(CLIP, rng) * rng.uniform(0.01, 0.5))) for _ in range(n)]
                        + [emb.clip_window(np.zeros(CLIP, np.int16)) for _ in range(n // 10)])

    def cut_windows():
        """The first 35-60 % of the wake phrase ("Hey Lu..."): must not fire before the word is complete."""
        return np.stack([emb.clip_window(to_int16(place(au[: int(len(au) * rng.uniform(0.35, 0.6))], rng)))
                         for _, au in pos[::3]])

    xp, wp = positive_windows()
    xn, wn = negative_windows()
    xr = noise_windows(400)
    xc = cut_windows()
    print(f"windows: {len(xp)} positive, {len(xn)} speech, {len(xr)} noise, {len(xc)} cut, "
          f"{time.time() - t0:.0f} s", flush=True)

    val_p = np.array([v in VALIDATION for v in wp])
    val_n = np.array([v in VALIDATION for v in wn])
    X = np.concatenate([xp[~val_p], xn[~val_n], xr[:300], xc])
    y = np.concatenate([np.ones((~val_p).sum()), np.zeros((~val_n).sum() + 300 + len(xc))])
    head = WakeHead.train(X, y, a.seed)
    pp = head.prob(xp[val_p])
    pn = head.prob(np.concatenate([xn[val_n], xr[300:]]))
    report = {"validation_voices": VALIDATION, "evaluation_voices_never_used": HELD_OUT,
              "validation_positive_windows": int(val_p.sum()), "validation_negative_windows": int(len(pn)),
              "user_clips": len(user), "windows": {}}
    for th in (0.5, 0.7, 0.8, 0.9):
        report["windows"][str(th)] = {"hit_pct": round(100 * float((pp >= th).mean()), 1),
                                      "false_window_pct": round(100 * float((pn >= th).mean()), 3)}
    report["detector"] = detector_grid(emb, head, [au for v, au in pos if v in VALIDATION],
                                       [au for v, au in neg if v in VALIDATION], rng)
    report["recommended"] = pick(report["detector"])
    print(json.dumps(report, indent=1), flush=True)

    final = WakeHead.train(np.concatenate([xp, xn, xr, xc]),
                           np.concatenate([np.ones(len(xp)), np.zeros(len(xn) + len(xr) + len(xc))]), a.seed)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    final.save(out)
    report["train_seconds"] = round(time.time() - t0, 1)
    report["final_training_windows"] = int(len(xp) + len(xn) + len(xr) + len(xc))
    out.with_suffix(".json").write_text(json.dumps(report, indent=1) + "\n")
    print("saved", out, f"{report['train_seconds']} s")


if __name__ == "__main__":
    main()
