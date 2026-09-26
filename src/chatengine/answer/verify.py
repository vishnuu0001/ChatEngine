"""Checks every generated sentence against the passages it cites."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from chatengine.common.models import RetrievalMatch
from chatengine.common.text import TOKEN_RE, normalise_evidence_whitespace, normalise_whitespace

URL_RE = re.compile(r"https?://[^\s\])}>,]+")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
DATE_RE = re.compile(r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}[./-]\d{1,2}[./-]\d{2,4})\b")
VERSION_RE = re.compile(r"\bv?\d+(?:\.\d+)+(?:[-+][A-Za-z0-9.-]+)?\b", re.IGNORECASE)
NUMBER_RE = re.compile(r"(?<![A-Za-z0-9])\d+(?:[.,]\d+)*(?:%|[A-Za-z]+)?(?![A-Za-z0-9])")
CODE_ID_RE = re.compile(r"\b(?=[A-Za-z0-9._/-]*[A-Z0-9._/-])[A-Za-z][A-Za-z0-9]*(?:[-_/.:][A-Za-z0-9]+)+\b")
NAME_RE = re.compile(r"\b(?:[A-Z][a-z]+(?:\s+|$)){2,}")
CRITICAL_PATTERNS = (URL_RE, EMAIL_RE, DATE_RE, VERSION_RE, NUMBER_RE, CODE_ID_RE, NAME_RE)
SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])(?:[\"')\]]*)\s+(?=[A-Z0-9])")

TOP_LEVEL_KEYS = {"found", "sentences", "not_covered"}
REQUIRED_SENTENCE_KEYS = {"text", "passage_ids", "evidence_quote"}
ALLOWED_SENTENCE_KEYS = REQUIRED_SENTENCE_KEYS | {"format"}
FORMATS = {"paragraph", "bullet", "code"}
MIN_QUOTE_CHARS = 8


@dataclass(frozen=True)
class SentenceResult:
    text: str
    passage_ids: tuple[str, ...]
    evidence_quote: str


@dataclass(frozen=True)
class Verification:
    index: int
    passed: bool
    reason: str
    sentence: SentenceResult | None


def _sentence_schema_error(item: Any) -> str | None:
    if (
        not isinstance(item, dict)
        or not REQUIRED_SENTENCE_KEYS.issubset(item)
        or not ALLOWED_SENTENCE_KEYS.issuperset(item)
    ):
        return "a sentence does not match the required schema"
    if not isinstance(item["text"], str) or not isinstance(item["evidence_quote"], str):
        return "sentence text or evidence quote is not a string"
    if not isinstance(item["passage_ids"], list) or not all(isinstance(v, str) for v in item["passage_ids"]):
        return "passage_ids is invalid"
    if item.get("format", "paragraph") not in FORMATS:
        return "sentence format is invalid"
    return None


def _schema_error(payload: Any) -> str | None:
    if not isinstance(payload, dict) or set(payload) != TOP_LEVEL_KEYS:
        return "response does not match the required top-level schema"
    if (
        not isinstance(payload["found"], bool)
        or not isinstance(payload["sentences"], list)
        or not isinstance(payload["not_covered"], str)
    ):
        return "response fields have invalid types"
    if payload["found"] != bool(payload["sentences"]):
        return "found and sentences are inconsistent"
    for item in payload["sentences"]:
        if error := _sentence_schema_error(item):
            return error
    return None


def critical_tokens(text: str) -> list[str]:
    values = [match.group(0).strip() for pattern in CRITICAL_PATTERNS for match in pattern.finditer(text)]
    return list(dict.fromkeys(value for value in values if value))


def _check_sentence(
    sentence: SentenceResult,
    available: dict[str, str],
    stopwords: frozenset[str],
    threshold: float,
) -> str | None:
    if SENTENCE_BOUNDARY_RE.search(sentence.text):
        return "sentence item contains multiple natural-language sentences"
    unknown = [pid for pid in sentence.passage_ids if pid not in available]
    if not sentence.passage_ids or unknown:
        return f"unknown passage ID(s): {', '.join(unknown) or 'none supplied'}"
    cited = "\n".join(available[pid] for pid in sentence.passage_ids)
    quote = normalise_evidence_whitespace(sentence.evidence_quote)
    quoted_exactly = any(
        quote in normalise_evidence_whitespace(available[pid]) for pid in sentence.passage_ids
    )
    if len(quote) < MIN_QUOTE_CHARS or not quoted_exactly:
        return "evidence quote is shorter than 8 characters or is not an exact cited substring"
    missing = [token for token in critical_tokens(sentence.text) if token not in cited]
    if missing:
        return f"critical token(s) absent from cited passages: {', '.join(missing)}"
    content_words = [
        m.group(0).casefold()
        for m in TOKEN_RE.finditer(sentence.text)
        if m.group(0).casefold() not in stopwords
    ]
    cited_words = {m.group(0).casefold() for m in TOKEN_RE.finditer(normalise_whitespace(cited))}
    ratio = sum(word in cited_words for word in content_words) / len(content_words) if content_words else 1.0
    if ratio < threshold:
        return f"content-word grounding {ratio:.3f} is below {threshold:.3f}"
    return None


def verify_payload(
    payload: Any,
    matches: list[RetrievalMatch],
    stopwords: frozenset[str],
    threshold: float = 0.60,
) -> tuple[list[Verification], str]:
    if schema_error := _schema_error(payload):
        return [Verification(0, False, schema_error, None)], ""
    available = {match.passage.passage_id: match.passage.text for match in matches}
    results: list[Verification] = []
    for index, item in enumerate(payload["sentences"], 1):
        sentence = SentenceResult(item["text"].strip(), tuple(item["passage_ids"]), item["evidence_quote"])
        failure = _check_sentence(sentence, available, stopwords, threshold)
        results.append(Verification(index, failure is None, failure or "passed", sentence))
    return results, payload["not_covered"]


def failure_retry_block(results: list[Verification]) -> str:
    lines = ["VERIFICATION FAILURES:"]
    for failure in (result for result in results if not result.passed):
        text = failure.sentence.text if failure.sentence else "<invalid response>"
        lines.append(f'- Sentence {failure.index}: "{text}" — {failure.reason}')
    lines.append("Rewrite the answer. Remove or correct every unsupported statement. Use only the passages.")
    return "\n".join(lines)
