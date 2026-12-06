"""Redaction before anything leaves the machine. Always on, never optional.

Secrets that look like keys or tokens are replaced by [REDACTED], the value
of a KEY=VALUE line whose name says it is secret is replaced (the name
stays, so the teacher still sees what the line was), email addresses, phone
numbers and IP addresses become [EMAIL], [PHONE] and [IP], and the user's
home folder becomes ~ (the secret patterns live in songe/redact.py,
shared with what Songe keeps locally). Redaction errs on the side of
removing too much: a lost token costs the teacher a little context, a
leaked one costs the user.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from ..redact import MARK, redact_secrets

__all__ = ["MARK", "home_paths", "redact", "redact_value"]

# Contact details and machine addresses: not secrets, but they say who or
# where. Each keeps a placeholder naming what it was, so an answer about an
# email field or a server address still reads.
EMAIL = re.compile(r"(?<![\w.%+\-])[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}\b")
# Only shapes that read as phone numbers: a +country code, a bracketed area
# code, 555-123-4567 / 555.123.4567, or a national number written with its
# trunk 0 (0116 555 0192, 020 7946 0018, 07700 900123, 01 23 45 67 89: 10 or
# 11 digits, checked in _phone). Other space-separated numbers are board rows,
# sizes and counts (a 2048 row "2048 1024 512 256") far more often.
PHONE = re.compile(
    r"(?<![\w.\-])(?:"
    r"\+\d{1,3}[\s.\-]?(?:\(\d{1,4}\)|\d{1,4})(?:[\s.\-]\d{2,4}){1,3}"
    r"|\(\d{2,4}\)[\s.\-]?\d{2,4}(?:[\s.\-]\d{2,4}){0,2}"
    r"|\d{3}[.\-]\d{3}[.\-]\d{4}"
    r"|0[1-9]\d{0,3}(?:[ .\-]\d{2,6}){1,4}"
    r")(?![\w\-]|\.\w)"  # a full stop may end the sentence
)
IPV4 = re.compile(r"(?<![\w.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?![\w.])")
# Loopback and "any" addresses say nothing about anyone and fill code samples.
OPEN_IPS = {"127.0.0.1", "0.0.0.0", "255.255.255.255"}


def _phone(match: re.Match) -> str:
    """A phone has 7 to 15 digits; a date (2026-11-30) or a version is not one."""
    digits = re.sub(r"\D", "", match.group(0))
    text = match.group(0)
    if not 7 <= len(digits) <= 15 or re.fullmatch(r"\d{4}[\-./]\d{1,2}[\-./]\d{1,2}", text.strip()):
        return text
    if text.startswith("0") and not 10 <= len(digits) <= 11:  # a national number has 10 or 11
        return text
    return "[PHONE]"


def home_paths(home: str | None = None) -> list[str]:
    """The spellings of the home folder to hide, longest first."""
    home = home if home is not None else str(Path.home())
    if not home or home in {"/", "\\"}:
        return []
    found = {home.rstrip("/\\")}
    found.add(home.replace("\\", "/").rstrip("/"))
    found.add(home.replace("/", "\\").rstrip("\\"))
    try:
        found.add(os.path.realpath(home).rstrip("/\\"))
    except OSError:
        pass
    return sorted((h for h in found if len(h) > 1), key=len, reverse=True)


def redact(text: str, home: str | None = None) -> str:
    """The text with secrets replaced by [REDACTED], contact details and IP
    addresses by placeholders, and the home folder by ~."""
    if not isinstance(text, str) or not text:
        return text
    text = redact_secrets(text)
    text = EMAIL.sub("[EMAIL]", text)
    text = IPV4.sub(lambda m: m.group(0) if m.group(0) in OPEN_IPS else "[IP]", text)
    text = PHONE.sub(_phone, text)
    for path in home_paths(home):
        # Only whole path components: /Users/ann, not /Users/anna.
        text = re.sub(re.escape(path) + r"(?=[/\\\s\"'`:;,)\]}]|$)", "~", text)
    return text


def redact_value(value, home: str | None = None):
    """Every string inside messages, tool calls and their arguments."""
    if isinstance(value, str):
        return redact(value, home)
    if isinstance(value, list):
        return [redact_value(v, home) for v in value]
    if isinstance(value, dict):
        return {k: redact_value(v, home) for k, v in value.items()}
    return value
