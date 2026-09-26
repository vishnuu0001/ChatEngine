"""Text handling shared across services.

Changing anything here changes snapshot ids, cache keys or verification outcomes, so it
is part of the determinism contract.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from importlib import resources
from pathlib import Path
from typing import Any

TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._\-/]*")


def normalise_question(question: str) -> str:
    value = unicodedata.normalize("NFC", question).replace("\r\n", "\n").replace("\r", "\n")
    return re.sub(r"[ \t]+", " ", value).strip()


def normalise_whitespace(value: str) -> str:
    value = unicodedata.normalize("NFC", value).replace("\r\n", "\n").replace("\r", "\n")
    value = "\n".join(re.sub(r"[ \t]+", " ", line).rstrip() for line in value.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", value).strip()


def normalise_evidence_whitespace(value: str) -> str:
    """Ignore presentation line wrapping when comparing an evidence quote."""
    # Models sometimes emit JSON-escaped line breaks inside the quote itself.
    value = value.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\t", "\t")
    return re.sub(r"\s+", " ", normalise_whitespace(value)).strip()


def load_stopwords(path: Path | None = None) -> frozenset[str]:
    if path is None:
        text = resources.files("chatengine.common").joinpath("stopwords.txt").read_text(encoding="utf-8")
    else:
        text = path.read_text(encoding="utf-8")
    return frozenset(
        line.strip().casefold()
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    )


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
