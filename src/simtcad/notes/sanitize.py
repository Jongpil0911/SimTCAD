"""Remove private or vendor-specific text before AI calls or vault writes."""

from __future__ import annotations

import ipaddress
import math
import os
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any

def _load_redaction_terms() -> list[str]:
    """Load optional local redaction terms, one literal term per line."""
    configured = os.environ.get("SIMTCAD_REDACT_TERMS_FILE")
    path = Path(configured).expanduser() if configured else Path.home() / ".config" / "simtcad" / "redact_terms.txt"
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except FileNotFoundError:
        if configured:
            raise
        return []
    return [line.strip() for line in lines if line.strip() and not line.lstrip().startswith("#")]


def _vendor_pattern(words: list[str]) -> re.Pattern | None:
    if not words:
        return None
    parts = []
    # Prefer longer terms so that overlapping terms are redacted completely.
    for w in sorted(set(words), key=lambda x: (-len(x), x.lower())):
        if len(w) <= 4 and w.isascii():
            parts.append(r"(?<![A-Za-z0-9])" + re.escape(w) + r"(?![A-Za-z0-9])")
        else:
            parts.append(re.escape(w))
    return re.compile("|".join(parts), re.I)


_SECRET_KEY = re.compile(
    r"(?:passw(?:or)?d|passwd|passphrase|secret|token|api[_-]?key|apikey|access[_-]?key|"
    r"private[_-]?key|authorization|credential|cookie|licen[cs]e[_-]?(?:server|file|key|path)|"
    r"lm[_-]?license|snps.*licen|licen[cs]e[_-]?host)",
    re.I,
)
_SAFE_KEYS = {"max_tokens", "token_count", "tokens"}

_PEM = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|$)", re.S)
_ASSIGN = re.compile(
    r"""(?ix)
    (?<![\w])
    (["']?[\w.-]*(?:passw(?:or)?d|passwd|passphrase|secret|token|api[_-]?key|apikey|access[_-]?key|
       private[_-]?key|authorization|credentials?|cookie|licen[cs]e[_-]?(?:server|file|key|host))[\w.-]*["']?)
    (\s*[:=]\s*)
    ("(?:\\.|[^"\\])*"|'[^'\n]*'|[^\s,;}\]]+)
    """
)
_TOKENS = re.compile(
    r"(?i)\b(?:bearer|basic)\s+[A-Za-z0-9._~+/=-]{6,}"
    r"|\bsk-[A-Za-z0-9_-]{12,}"
    r"|\bgh[pousr]_[A-Za-z0-9]{16,}"
    r"|\bgithub_pat_[A-Za-z0-9_]{16,}"
    r"|\bAKIA[A-Z0-9]{16}\b"
    r"|\bxox[baprs]-[A-Za-z0-9-]{10,}"
    r"|\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"
)
_LICENSE_LINE = re.compile(
    r"(?im)^.*(?:LM_LICENSE_FILE|SNPSLMD_LICENSE_FILE|SALT_LSERV|CDS_LIC_FILE).*$"
)
_PORT_LICENSE = re.compile(r"(?<![\w])\d{2,6}@[A-Za-z0-9_.:-]+(?:;[^\s,;]+@[^\s,;]+)*")
_LICENSE_TEXT = re.compile(
    r"(?i)\b(?:licen[cs]e\s*(?:server|host)|라이선스\s*서버|license)\s*(?:[:=]|is|at)?\s*"
    r"(?:\[[^\]\n]+\]|(?:localhost|[\w-]+(?:\.[\w-]+)+|\d{2,6}@[\w.-]+)(?::\d+)?)"
)
_URL_CRED = re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://)[^\s/@:]+:[^\s/@]+@")
_URL_USER = re.compile(r"(?i)\b(https?|ftp)://[^\s/@]+@")
_IPV4 = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?!\d|\.\d)")
_IPV6 = re.compile(r"(?<![A-Za-z0-9_:])(?:[0-9A-Fa-f]{0,4}:){2,7}(?:(?:\d{1,3}\.){3}\d{1,3}|[0-9A-Fa-f]{0,4})(?:%[\w]+)?(?![A-Za-z0-9_:])")


def is_secret_key(key: Any) -> bool:
    k = str(key)
    return k.lower() not in _SAFE_KEYS and bool(_SECRET_KEY.search(k))


def _ipv4(m: re.Match) -> str:
    try:
        ipaddress.IPv4Address(m.group(0))
    except ValueError:
        return m.group(0)
    return "[REDACTED-IP]"


def _ipv6(m: re.Match) -> str:
    s = m.group(0)
    try:
        ipaddress.IPv6Address(s.split("%")[0])
    except ValueError:
        return s
    return "[REDACTED-IP]"


def scrub(text: str, extra_terms: list[str] | tuple[str, ...] = ()) -> str:
    s = str(text)
    # Exact values of secret environment variables must never leak.
    for k, v in os.environ.items():
        if len(v) >= 6 and (is_secret_key(k) or k.upper().endswith(("LICENSE", "LICENSE_FILE"))):
            if v in s:
                s = s.replace(v, "[REDACTED-SECRET]")
    s = _PEM.sub("[REDACTED-SECRET]", s)
    s = _LICENSE_LINE.sub("[REDACTED-LICENSE]", s)
    s = _TOKENS.sub("[REDACTED-SECRET]", s)
    s = _ASSIGN.sub(lambda m: m.group(0) if m.group(1).strip("\"'").lower() in _SAFE_KEYS
                    else m.group(1) + m.group(2) + "[REDACTED-SECRET]", s)
    s = _URL_CRED.sub(lambda m: m.group(1) + "[REDACTED-SECRET]@", s)
    s = _URL_USER.sub(lambda m: m.group(1) + "://[REDACTED-SECRET]@", s)
    s = _PORT_LICENSE.sub("[REDACTED-LICENSE]", s)
    s = _LICENSE_TEXT.sub("[REDACTED-LICENSE]", s)
    s = _IPV6.sub(_ipv6, s)
    s = _IPV4.sub(_ipv4, s)
    vendor = _vendor_pattern(_load_redaction_terms())
    if vendor is not None:
        s = vendor.sub("commercial-tcad", s)
    for term in extra_terms:
        if term:
            s = re.sub(re.escape(term), "[REDACTED]", s, flags=re.I)
    return s


def plain(value: Any, depth: int = 0) -> Any:
    """Convert data to JSON-compatible values."""
    if depth > 30:
        return "[truncated]"
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): plain(v, depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [plain(v, depth + 1) for v in value]
    if hasattr(value, "tolist"):
        try:
            return plain(value.tolist(), depth + 1)
        except Exception:
            pass
    return str(value)


def clean(value: Any, extra_terms: list[str] | tuple[str, ...] = ()) -> Any:
    value = plain(value)
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k, v in value.items():
            key = scrub(k, extra_terms)
            out[key] = "[REDACTED-SECRET]" if is_secret_key(k) else clean(v, extra_terms)
        return out
    if isinstance(value, list):
        return [clean(v, extra_terms) for v in value]
    if isinstance(value, str):
        return scrub(value, extra_terms)
    return value
