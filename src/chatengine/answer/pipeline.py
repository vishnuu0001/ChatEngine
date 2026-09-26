from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Protocol

from chatengine.answer.cache import ResponseCache, cache_key
from chatengine.answer.ollama import InvalidModelOutputError, ModelIdentity
from chatengine.answer.verify import Verification, failure_retry_block, verify_payload
from chatengine.common.framework import (
    EMPTY_QUERY,
    FRAMEWORK_NAME,
    FRAMEWORK_VERSION,
    NOT_FOUND,
    PIPELINE_STAGES,
)
from chatengine.common.models import RetrievalMatch, SearchResult
from chatengine.common.text import canonical_json, normalise_question

NOT_FOUND_BYTES = NOT_FOUND.encode("utf-8")
EMPTY_QUERY_BYTES = EMPTY_QUERY.encode("utf-8")
VERIFICATION_ALGORITHM = "verified-merge-v2"
JSON_CORRECTION = (
    "The previous response was not valid JSON matching the required schema. "
    "Rewrite the answer once. Output only the required JSON object with no markdown or commentary."
)
DIAGNOSTIC_NOT_COVERED_TERMS = (
    "verification",
    "grounding",
    "threshold",
    "retry",
    "cited passage",
    "passage selection",
    "final answer",
    "content-word",
)


class Retriever(Protocol):
    async def search(self, question: str, snapshot_id: str | None) -> SearchResult: ...


class Generator(Protocol):
    async def model_identity(self, *, allow_model_change: bool = False) -> ModelIdentity: ...

    async def answer(
        self, matches: list[RetrievalMatch], question: str, failure_block: str = ""
    ) -> dict[str, Any]: ...


@dataclass(frozen=True)
class _Outcome:
    payload: dict[str, Any]
    checks: list[Verification]
    retry_used: bool


def _verified_items(payload: dict[str, Any], checks: list[Verification]) -> list[dict[str, Any]]:
    """Return the sentences that passed verification, keeping their presentation format."""
    items = []
    for result in checks:
        if not result.passed or not result.sentence:
            continue
        source = payload["sentences"][result.index - 1]
        items.append(
            {
                "text": result.sentence.text,
                "passage_ids": list(result.sentence.passage_ids),
                "evidence_quote": result.sentence.evidence_quote,
                "format": source.get("format", "paragraph"),
            }
        )
    return items


def _merge_verified(*groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # A retry can regenerate an already verified sentence with a different quote. Show it
    # once and keep the citation from the earlier attempt.
    merged: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for item in (item for group in groups for item in group):
        key = (item["text"], item["format"])
        if key not in seen:
            seen.add(key)
            merged.append(item)
    return merged


def _verification_metadata(results: list[Verification], removed: bool) -> list[dict[str, Any]]:
    def status(result: Verification) -> str:
        if result.passed:
            return "passed"
        return f"{'removed' if removed else 'failed'}: {result.reason}"

    return [{"sentence": result.index, "status": status(result)} for result in results]


def _safe_not_covered(value: Any) -> str:
    """Keep user-facing coverage gaps while hiding internal model/verifier commentary."""
    if not isinstance(value, str):
        return ""
    text = value.strip()
    if any(term in text.casefold() for term in DIAGNOSTIC_NOT_COVERED_TERMS):
        return ""
    return text


def render_response(
    payload: dict[str, Any],
    search: SearchResult,
    identity: ModelIdentity,
    verification: list[dict[str, Any]],
    retry_used: bool,
) -> bytes:
    rank = {match.passage.passage_id: index for index, match in enumerate(search.matches, 1)}
    match_by_id = {match.passage.passage_id: match for match in search.matches}
    answer_blocks = []
    used_ids: list[str] = []
    quote_by_id: dict[str, str] = {}
    for item in payload["sentences"]:
        ids = [pid for pid in item["passage_ids"] if pid in rank]
        answer_blocks.append({"format": item.get("format", "paragraph"), "text": item["text"].strip()})
        for pid in ids:
            if pid not in used_ids:
                used_ids.append(pid)
        if ids:
            quote_by_id.setdefault(ids[0], item["evidence_quote"])

    sources = []
    for pid in sorted(used_ids, key=rank.__getitem__):
        passage = match_by_id[pid].passage
        sources.append(
            {
                "number": rank[pid],
                "title": passage.page_title,
                "url": passage.page_url,
                "version": passage.page_version,
                "passage_id": pid,
                "evidence_quote": quote_by_id.get(pid, "Cited passage; see the source page."),
            }
        )

    result = {
        "answer": "\n".join(block["text"] for block in answer_blocks),
        "answer_blocks": answer_blocks,
        "not_covered": _safe_not_covered(payload.get("not_covered", "")),
        "sources": sources,
        "metadata": {
            "rag_framework": FRAMEWORK_NAME,
            "rag_framework_version": FRAMEWORK_VERSION,
            "pipeline_stages": list(PIPELINE_STAGES),
            "vector_similarity_used": False,
            "snapshot_id": search.snapshot_id,
            "model": identity.model,
            "model_digest": identity.digest,
            "query_words": search.query_words,
            "regex_patterns": search.regex_patterns,
            "passages": [match.metadata() for match in search.matches],
            "K": search.config.get("top_k"),
            "candidate_source": search.candidate_source,
            "verification": verification,
            "retry_used": retry_used,
            # Records how the bytes were first produced. A cache hit must return the stored
            # bytes unchanged, so this is never rewritten to "hit".
            "cache": "miss",
        },
    }
    return canonical_json(result).encode("utf-8")


class AnswerPipeline:
    def __init__(
        self,
        retriever: Retriever,
        generator: Generator,
        stopwords: frozenset[str],
        *,
        grounding_threshold: float,
        cache: ResponseCache | None = None,
    ) -> None:
        self._retriever = retriever
        self._generator = generator
        self._stopwords = stopwords
        self._threshold = grounding_threshold
        self._cache = cache

    async def ask(
        self, question: str, snapshot_id: str | None = None, *, allow_model_change: bool = False
    ) -> bytes:
        question = normalise_question(question)
        search = await self._retriever.search(question, snapshot_id)
        if search.empty_query:
            return EMPTY_QUERY_BYTES
        if not search.matches or search.snapshot_id is None:
            return NOT_FOUND_BYTES

        identity = await self._generator.model_identity(allow_model_change=allow_model_change)
        verification_config = {"grounding_threshold": self._threshold, "algorithm": VERIFICATION_ALGORITHM}
        key = cache_key(question, search.snapshot_id, identity.digest, search.config, verification_config)
        if self._cache and (cached := await asyncio.to_thread(self._cache.get, key)) is not None:
            return cached

        outcome = await self._generate_verified(search.matches, question)
        if outcome is None:
            return NOT_FOUND_BYTES
        verification = _verification_metadata(outcome.checks, removed=outcome.retry_used)
        response = render_response(outcome.payload, search, identity, verification, outcome.retry_used)
        if self._cache:
            await asyncio.to_thread(self._cache.put, key, search.snapshot_id, response)
        return response

    def _verify(
        self, payload: dict[str, Any], matches: list[RetrievalMatch]
    ) -> tuple[list[Verification], str]:
        return verify_payload(payload, matches, self._stopwords, self._threshold)

    async def _generate_verified(self, matches: list[RetrievalMatch], question: str) -> _Outcome | None:
        """Generate, verify and allow one correction attempt in total."""
        retry_used = False
        try:
            payload = await self._generator.answer(matches, question)
        except InvalidModelOutputError:
            retry_used = True
            try:
                payload = await self._generator.answer(matches, question, JSON_CORRECTION)
            except InvalidModelOutputError:
                return None

        checks, not_covered = self._verify(payload, matches)
        all_checks = list(checks)
        failed = any(not result.passed for result in checks)

        if failed and not retry_used:
            retry_used = True
            try:
                retry = await self._generator.answer(matches, question, failure_retry_block(checks))
            except InvalidModelOutputError:
                return None
            retry_checks, retry_not_covered = self._verify(retry, matches)
            all_checks.extend(retry_checks)
            items = _merge_verified(_verified_items(payload, checks), _verified_items(retry, retry_checks))
            # Verification failures stay in the audit metadata; `not_covered` only carries a
            # coverage gap that the corrected answer itself reported.
            not_covered = retry_not_covered
        elif failed:
            items = _verified_items(payload, checks)
        elif not payload.get("found"):
            return None
        else:
            return _Outcome(payload, all_checks, retry_used)

        if not items:
            return None
        return _Outcome(
            {"found": True, "sentences": items, "not_covered": not_covered}, all_checks, retry_used
        )
