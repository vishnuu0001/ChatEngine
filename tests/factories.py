"""Builders for the domain objects the tests keep needing."""

from __future__ import annotations

from chatengine.common.models import Passage, RetrievalMatch, SearchResult
from chatengine.common.text import sha256_hex
from chatengine.ingestion.models import PageDocument


def make_page(page_id: str, title: str, text: str, version: int = 1) -> PageDocument:
    return PageDocument(
        page_id=page_id,
        title=title,
        version=version,
        last_modified="2026-01-01T00:00:00Z",
        parent_id="root",
        ancestor_path="Root",
        web_url=f"https://example.test/wiki/{page_id}",
        storage_body=f"<p>{text}</p>",
        text=text,
        text_sha256=sha256_hex(text),
    )


def make_passage(
    passage_id: str,
    title: str,
    text: str,
    *,
    ordinal: int = 0,
    heading_path: str = "",
    snapshot_id: str = "snap",
) -> Passage:
    return Passage(
        passage_id=passage_id,
        snapshot_id=snapshot_id,
        page_id=passage_id.split(":")[0],
        page_title=title,
        page_version=1,
        page_url="https://example.test",
        ancestor_path="Root",
        heading_path=heading_path,
        ordinal=ordinal,
        text=text,
        sha256="hash",
    )


def make_match(passage: Passage, word: str = "SLA") -> RetrievalMatch:
    return RetrievalMatch(passage, 1, 16, [word], {word: 1}, {word: [(0, len(word))]})


def search_result(matches: list[RetrievalMatch], snapshot_id: str = "snap") -> SearchResult:
    return SearchResult(
        empty_query=False,
        snapshot_id=snapshot_id,
        candidate_source="in-memory-regex",
        query_words=["SLA", "target"],
        regex_patterns=[],
        config={"top_k": 8, "candidate_source": "in-memory-regex"},
        matches=matches,
    )
