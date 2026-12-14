"""Phrases that are never sent to the backend, and redaction for the log.

The check runs on the transcript before any backend call. Anything that would change, delete,
pay, send or unlock is answered with a fixed reply: do it on a screen, where you can read it.
A model cannot be talked out of a rule it never sees.
"""

import re

BLOCKED = [
    # change the machine
    r"\binstal", r"\buninstall", r"\bdesinstal", r"\bdeploy", r"\bdespleg", r"\bdespliega", r"\brollback",
    r"\bupdate\b", r"\bactualiza", r"\bupgrade", r"\bsudo\b", r"\brm\b",
    r"\bshut ?down", r"\breboot", r"\brestart", r"\bapag[ae]", r"\breinici",
    # delete
    r"\bdelete", r"\bremove", r"\berase", r"\bwipe", r"\bborr[aeo]", r"\belimin",
    # secrets and access
    r"\bpassword", r"\bcontraseñ", r"\btoken", r"\bapi ?key", r"\bcredential", r"\bcredencial",
    r"\bclave", r"\bllave", r"\bpermission", r"\bpermis", r"\bbypass", r"\boverride", r"\bunlock",
    r"\bdesbloque", r"\babre la puerta", r"\bopen the door",
    # money
    r"\bpay\b", r"\bpayment", r"\bpag[aoó]", r"\bcobr", r"\btransfer", r"\bbuy\b", r"\bcompra", r"\bpurchase",
    # send things to people
    r"\bsend\b", r"\benv[ií]a", r"\bmanda(?:r|le|lo|la)?\b", r"\bemail", r"\bcorreo", r"\bpublica",
    # code
    r"\bcommit", r"\bpush\b", r"\bmerge",
]
_BLOCKED = re.compile("|".join(BLOCKED), re.IGNORECASE)

_REDACT = [
    (re.compile(r"(?i)\b(password|contraseña|token|clave|secret[oa]?|api[ _-]?key)\b(?:\s*(?:is|es|:|=))?\s*\S+"),
     r"\1 [hidden]"),
    (re.compile(r"\b[A-Za-z0-9_\-]{32,}\b"), "[long value hidden]"),
    (re.compile(r"\b\d{6}\b"), "[code hidden]"),
    (re.compile(r"\b\d{13,19}\b"), "[number hidden]"),
]


def blocked(text: str) -> str | None:
    """The matched fragment if the request must not reach the backend, else None."""
    m = _BLOCKED.search(text or "")
    return m.group(0) if m else None


def redact(value):
    if not isinstance(value, str):
        return value
    for rx, repl in _REDACT:
        value = rx.sub(repl, value)
    return value
