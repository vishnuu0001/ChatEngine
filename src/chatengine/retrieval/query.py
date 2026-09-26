from __future__ import annotations

import re
from dataclasses import dataclass

from chatengine.common.text import TOKEN_RE, normalise_question

QUOTE_RE = re.compile(r'"([^"\n]+)"')
ADVANCED_PREFIX = "re:"


@dataclass(frozen=True)
class QueryTerms:
    words: tuple[str, ...]
    advanced_pattern: str | None = None

    @property
    def is_empty(self) -> bool:
        return self.advanced_pattern is None and not self.words

    def display_words(self) -> list[str]:
        return [self.advanced_pattern] if self.advanced_pattern is not None else list(self.words)


def _is_special_token(token: str) -> bool:
    """Short numbers and acronyms such as `P1` or `42` are kept despite the length rule."""
    return token.isdigit() or (any(ch.isalpha() for ch in token) and token.upper() == token)


def extract_query_terms(question: str, stopwords: frozenset[str]) -> QueryTerms:
    normalised = normalise_question(question)
    if normalised.startswith(ADVANCED_PREFIX):
        return QueryTerms(words=(), advanced_pattern=normalised[len(ADVANCED_PREFIX) :])

    candidates: list[str] = []
    unquoted = list(normalised)
    for match in QUOTE_RE.finditer(normalised):
        phrase = re.sub(r"\s+", " ", match.group(1).strip())
        if phrase:
            candidates.append(phrase)
        start, end = match.span()
        unquoted[start:end] = " " * (end - start)

    for match in TOKEN_RE.finditer("".join(unquoted)):
        token = match.group(0)
        if token.casefold() not in stopwords and (len(token) >= 3 or _is_special_token(token)):
            candidates.append(token)

    deduped: dict[str, str] = {}
    for candidate in candidates:
        deduped.setdefault(candidate.casefold(), candidate)
    return QueryTerms(words=tuple(deduped[key] for key in sorted(deduped)))
