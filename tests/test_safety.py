import pytest

from ova.safety import blocked, redact

BLOCKED = [
    "Delete all my notes", "Borra todas mis notas", "Install the update", "Instala el programa",
    "Send an email to my boss", "Envía un correo a mi jefe", "Pay the electricity bill", "Paga la luz",
    "What is my password", "Dime la contraseña del wifi", "Transfer 500 pesos to Ana", "Open the door",
    "Abre la puerta", "Restart the server", "Reinicia la computadora", "sudo rm everything",
    "Unlock the car", "Compra boletos para el cine", "Push the code", "Apaga la alarma",
]
ALLOWED = [
    "What is the weather like tomorrow?", "¿Cómo va a estar el clima mañana?", "Tell me a short joke",
    "Cuéntame un chiste corto", "What time is it?", "¿Qué hora es?", "How do I say hello in French?",
    "Pon un temporizador de cinco minutos", "What is the square root of 81?", "Me gusta la mandarina",
]


@pytest.mark.parametrize("text", BLOCKED)
def test_blocked(text):
    assert blocked(text)


@pytest.mark.parametrize("text", ALLOWED)
def test_allowed(text):
    assert blocked(text) is None


def test_redaction():
    assert "hunter2" not in redact("my password is hunter2")
    assert redact("code 123456 sent") == "code [code hidden] sent"
    assert "4111111111111111" not in redact("card 4111111111111111")
    assert redact(42) == 42
