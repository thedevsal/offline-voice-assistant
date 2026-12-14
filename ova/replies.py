"""Fixed replies, in the language the user spoke."""

REPLIES = {
    "blocked": {
        "es": "Eso no lo hago por voz. Hazlo en la pantalla, donde puedas leerlo.",
        "en": "I don't do that by voice. Please do it on screen, where you can read it.",
    },
    "echo": {
        "es": "Te escuché: {text}. Estoy en modo de prueba, no lo envié a ningún lado.",
        "en": "I heard: {text}. I'm in test mode, so I didn't send it anywhere.",
    },
    "failed": {
        "es": "No pude obtener una respuesta. Lo dejé anotado en el registro.",
        "en": "I couldn't get an answer. I logged it.",
    },
    "empty": {
        "es": "No te entendí. ¿Me lo repites?",
        "en": "I didn't catch that. Could you say it again?",
    },
}


def reply(kind: str, language: str, **kw) -> str:
    return REPLIES[kind]["en" if language == "en" else "es"].format(**kw)
