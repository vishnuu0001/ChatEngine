"""Data exchanged between services. Each type round-trips through JSON unchanged."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Passage:
    passage_id: str
    snapshot_id: str
    page_id: str
    page_title: str
    page_version: int
    page_url: str
    ancestor_path: str
    heading_path: str
    ordinal: int
    text: str
    sha256: str


@dataclass(frozen=True)
class RetrievalMatch:
    passage: Passage
    tier: int
    score: int
    matched_words: list[str]
    counts: dict[str, int]
    spans: dict[str, list[tuple[int, int]]]
    metadata_matches: dict[str, list[str]] = field(default_factory=dict)

    def metadata(self) -> dict[str, Any]:
        return {
            "passage_id": self.passage.passage_id,
            "matched_words": self.matched_words,
            "counts": self.counts,
            "spans": {term: [list(span) for span in spans] for term, spans in self.spans.items()},
            "metadata_matches": self.metadata_matches,
            "tier": self.tier,
            "score": self.score,
        }


@dataclass(frozen=True)
class SearchResult:
    empty_query: bool
    snapshot_id: str | None = None
    candidate_source: str = ""
    query_words: list[str] = field(default_factory=list)
    regex_patterns: list[str] = field(default_factory=list)
    config: dict[str, Any] = field(default_factory=dict)
    matches: list[RetrievalMatch] = field(default_factory=list)
