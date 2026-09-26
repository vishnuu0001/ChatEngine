"""Whole-word matching and the stable ranking tuple applied to regex candidates."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import regex as safe_regex

from chatengine.common.models import Passage, RetrievalMatch
from chatengine.retrieval.errors import QueryRejectedError
from chatengine.retrieval.query import QueryTerms

# A passage must contain at least this share of the query words to be considered.
MIN_TERM_SHARE = 0.60
ADVANCED_REGEX_TIMEOUT_SECONDS = 2.0
MAX_COUNT_BONUS = 20
METADATA_BONUS = 5


@dataclass(frozen=True)
class CompiledTerm:
    term: str
    display_pattern: str
    pattern: re.Pattern[str]


def pattern_text(term: str, simple_plurals: bool = False) -> str:
    if " " in term:
        forms = r"\s+".join(re.escape(part) for part in term.split())
    else:
        escaped = re.escape(term)
        forms = f"(?:{escaped}|{escaped}s|{escaped}es)" if simple_plurals else escaped
    return r"(?<![A-Za-z0-9])" + forms + r"(?![A-Za-z0-9])"


def compile_terms(terms: QueryTerms, simple_plurals: bool = False) -> list[CompiledTerm]:
    compiled = []
    for term in terms.words:
        value = pattern_text(term, simple_plurals)
        compiled.append(CompiledTerm(term, value, re.compile(value, re.IGNORECASE)))
    return compiled


def minimum_matches(term_count: int) -> int:
    return math.ceil(MIN_TERM_SHARE * term_count) if term_count else 0


def _passage_order(passage: Passage) -> tuple[str, str, int]:
    return passage.page_title.casefold(), passage.page_id, passage.ordinal


def _match_order(match: RetrievalMatch) -> tuple[int, int, str, str, int]:
    return (match.tier, -match.score, *_passage_order(match.passage))


def _advanced_match(pattern: str, passage: Passage) -> RetrievalMatch | None:
    timeout = ADVANCED_REGEX_TIMEOUT_SECONDS
    try:
        compiled = safe_regex.compile(pattern, safe_regex.IGNORECASE | safe_regex.MULTILINE)
        found = list(compiled.finditer(passage.text, timeout=timeout))
        title_found = bool(compiled.search(f"{passage.page_title}\n{passage.heading_path}", timeout=timeout))
    except (safe_regex.error, TimeoutError) as exc:
        raise QueryRejectedError(f"Advanced regex rejected or timed out: {exc}") from exc
    if not found and not title_found:
        return None
    count = len(found) + int(title_found)
    return RetrievalMatch(
        passage=passage,
        tier=1,
        score=10 + min(count, MAX_COUNT_BONUS) + (METADATA_BONUS if title_found else 0),
        matched_words=[pattern],
        counts={pattern: count},
        spans={pattern: [(m.start(), m.end()) for m in found]},
        metadata_matches={pattern: ["title_or_heading"] if title_found else []},
    )


def _word_match(passage: Passage, compiled: list[CompiledTerm]) -> RetrievalMatch | None:
    matched: list[str] = []
    counts: dict[str, int] = {}
    spans: dict[str, list[tuple[int, int]]] = {}
    metadata_matches: dict[str, list[str]] = {}
    meta = f"{passage.page_title}\n{passage.heading_path}\n{passage.ancestor_path}"
    for item in compiled:
        text_matches = list(item.pattern.finditer(passage.text))
        meta_match = item.pattern.search(meta) is not None
        if text_matches or meta_match:
            matched.append(item.term)
            counts[item.term] = len(text_matches) + int(meta_match)
            spans[item.term] = [(m.start(), m.end()) for m in text_matches]
            metadata_matches[item.term] = ["title_or_heading"] if meta_match else []
    if len(matched) < minimum_matches(len(compiled)):
        return None
    tier = 1 if len(matched) == len(compiled) else 2
    score = (
        10 * len(matched)
        + min(sum(counts.values()), MAX_COUNT_BONUS)
        + (METADATA_BONUS if any(metadata_matches.values()) else 0)
    )
    return RetrievalMatch(passage, tier, score, matched, counts, spans, metadata_matches)


def rank_candidates(
    passages: list[Passage],
    terms: QueryTerms,
    *,
    top_k: int = 8,
    simple_plurals: bool = False,
) -> tuple[list[RetrievalMatch], list[str]]:
    ordered = sorted(passages, key=_passage_order)
    if terms.advanced_pattern is not None:
        pattern = terms.advanced_pattern
        advanced = [m for p in ordered if (m := _advanced_match(pattern, p))]
        advanced.sort(key=_match_order)
        return advanced[:top_k], [pattern]

    compiled = compile_terms(terms, simple_plurals)
    results = [m for p in ordered if (m := _word_match(p, compiled))]
    results.sort(key=_match_order)
    # Partial matches are a fallback, not extra context. Mixing them with exact matches
    # can pull in an unrelated page that merely shares common query words and hand the
    # generator grounded but irrelevant facts.
    if any(match.tier == 1 for match in results):
        results = [match for match in results if match.tier == 1]
    return results[:top_k], [item.display_pattern for item in compiled]
