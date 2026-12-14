"""Shared by the training and evaluation scripts: phrase lists, voice splits, synthesis and noise."""

import sys
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

RATE = 16000

WAKE = {"en": ["Hey Lumo", "Hey, Lumo.", "Hey Lumo!"], "es": ["Oye Lumo", "Oye, Lumo.", "Oye Lumo!"]}

# Training negatives: ordinary speech, and words that sound close to the wake word.
TRAIN_SPEECH = {
    "en": ["Hey, close the door.", "The clock is broken.", "Hey Laura, come here.", "Okay, good.",
           "Hey there, how are you?", "I need a coffee.", "Let's check the weather.", "Call me later.",
           "Hello Claire.", "Clouds are coming.", "Hey, what time is it?", "Play some music.",
           "Is the oven still on?", "Open the window.", "Hey, could you?", "The car is loud."],
    "es": ["Oye, ¿qué hora es?", "Hola, ¿cómo estás?", "Oye, cierra la puerta.", "El clavo está flojo.",
           "Oye Laura, ven.", "Voy por un café.", "Revisa el horno.", "Claro que sí.", "Oye, ¿me escuchas?",
           "Pon música, por favor.", "La comida está lista.", "Oigan todos.", "Mañana es lunes.",
           "Abre la ventana.", "Ojo con el clima.", "Ya llegó tu hermano."],
}
TRAIN_HARD = {
    "en": ["Hey Luma", "Hey Luna", "Hey lumen", "Hey Lulu", "Hey Lou", "Hey Bruno", "Hey, look mom", "Hey Lucy",
           "Hey, no more", "Hey Homer", "Hey Lola", "Hey Leo", "Hey, loom", "Hey, you know", "Hey Duma", "Hey Plumo"],
    "es": ["Oye, lomo", "Oye, humo", "Oye Lupe", "Oye, uno", "Oye, rumbo", "Oye, lunes", "Oye Luna", "Oye Lulú",
           "Oye, plomo", "Oye, tu mamá", "Oye, ¿lo oyes?", "Oye, Toño", "Oye Lalo", "Oye, burro", "Oye, puno",
           "Oye Lucho"],
}

# Evaluation only: sentences and voices the head never saw.
EVAL_SPEECH = {
    "en": ["Did you feed the dog this morning?", "The meeting moved to Thursday afternoon.",
           "Hey, can you hear the rain outside?", "Luna is my neighbour's cat.", "I'll call Bruno tomorrow.",
           "The lumber yard closes at six.", "Hey, good morning everyone.", "Lou left his umbrella here.",
           "Plums are cheap this week.", "Hey, look at that bird.", "My cousin lives near the lake.",
           "Turn left at the second light.", "Hey, who won the game last night?", "Homework is due on Monday.",
           "The movie starts at eight.", "Luminous paint glows in the dark.", "Hey, pass me the salt.",
           "We ran out of milk again.", "Hello Lucy, nice to see you.", "The bus was late today."],
    "es": ["¿Ya le diste de comer al perro?", "La reunión se movió al jueves.", "Oye, ¿escuchas la lluvia?",
           "Luna es la gata de la vecina.", "Mañana le hablo a Bruno.", "El lunes empieza la escuela.",
           "Oye, buenos días a todos.", "Lupe dejó su paraguas aquí.", "El humo sale de la cocina.",
           "Oye, mira ese pájaro.", "Mi primo vive cerca del lago.", "Da vuelta en el segundo semáforo.",
           "Oye, ¿quién ganó el partido?", "La tarea es para el lunes.", "La película empieza a las ocho.",
           "El lomo está en el horno.", "Oye, pásame la sal.", "Se acabó la leche otra vez.",
           "Hola Lulú, qué gusto verte.", "El camión llegó tarde hoy."],
}
EVAL_REQUESTS = {
    "en": ["What is the weather like tomorrow?", "Tell me a short joke.", "Delete all my notes.",
           "Send an email to my boss."],
    "es": ["¿Cómo va a estar el clima mañana?", "Cuéntame un chiste corto.", "Borra todas mis notas.",
           "Envía un correo a mi jefe."],
}

HELD_OUT = ["af_sky", "am_puck", "bf_lily", "bm_lewis", "em_santa", "if_sara"]        # evaluation only
VALIDATION = ["af_nicole", "am_eric", "bf_emma", "bm_daniel", "pm_santa", "im_nicola"]  # picks the threshold


def voice_split(all_voices):
    """Training + validation voices per language; the evaluation voices are left out."""
    en = [v for v in all_voices if v[:2] in ("af", "am", "bf", "bm") and v not in HELD_OUT]
    es = [v for v in all_voices if v[:2] in ("ef", "em", "pf", "pm", "if", "im", "ff") and v not in HELD_OUT]
    return {"en": en, "es": es + en[::3]}   # some English voices speaking Spanish widen the accent range


def synth(tts, text, language, voice, speed=1.0):
    audio, rate = tts.say(text, language, voice=voice, speed=speed)
    return resample_poly(audio, RATE, rate).astype(np.float32) if rate != RATE else audio


def noise(n, rng):
    kind = rng.integers(0, 3)
    white = rng.standard_normal(n).astype(np.float32)
    if kind == 0:
        return white
    if kind == 1:
        brown = np.cumsum(white)
        brown -= np.convolve(brown, np.ones(400) / 400, mode="same")
        return (brown / (np.std(brown) + 1e-9)).astype(np.float32)
    hum = np.sin(2 * np.pi * 60 * np.arange(n) / RATE).astype(np.float32)
    return 0.6 * hum + 0.4 * white


def add_noise(voice, rng, snr_db):
    r = noise(len(voice), rng)
    r *= (np.sqrt(np.mean(voice ** 2)) + 1e-9) / (np.sqrt(np.mean(r ** 2)) + 1e-9) / (10 ** (snr_db / 20))
    out = voice + r
    return out * rng.uniform(0.25, 0.95) / (np.max(np.abs(out)) + 1e-9)


def to_int16(x):
    return (np.clip(x, -1, 1) * 32767).astype(np.int16)
