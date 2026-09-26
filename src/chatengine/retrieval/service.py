from __future__ import annotations

import asyncio
from typing import Any

from chatengine.common.framework import FRAMEWORK_NAME, FRAMEWORK_VERSION
from chatengine.common.models import SearchResult
from chatengine.retrieval.errors import NoSnapshotError
from chatengine.retrieval.query import extract_query_terms
from chatengine.retrieval.ranking import rank_candidates
from chatengine.retrieval.repository import ChunkRepository

RANKING_ALGORITHM = "tier-all-preferred-else-ceil-60-v2"


class SearchService:
    def __init__(
        self,
        repository: ChunkRepository,
        stopwords: frozenset[str],
        *,
        top_k: int,
        simple_plurals: bool,
    ) -> None:
        self._repository = repository
        self._stopwords = stopwords
        self._top_k = top_k
        self._simple_plurals = simple_plurals

    @property
    def config(self) -> dict[str, Any]:
        """Everything that shapes a result; the answer service folds it into its cache key."""
        return {
            "framework": FRAMEWORK_NAME,
            "framework_version": FRAMEWORK_VERSION,
            "top_k": self._top_k,
            "match_simple_plurals": self._simple_plurals,
            "algorithm": RANKING_ALGORITHM,
            "candidate_source": self._repository.candidate_source,
        }

    async def search(self, question: str, snapshot_id: str | None = None) -> SearchResult:
        terms = extract_query_terms(question, self._stopwords)
        if terms.is_empty:
            return SearchResult(empty_query=True)
        chosen = snapshot_id or await self._repository.latest_snapshot()
        if not chosen:
            raise NoSnapshotError
        candidates = await self._repository.regex_candidates(chosen, terms, self._simple_plurals)
        # Advanced patterns may take up to the regex timeout, so keep them off the event loop.
        matches, patterns = await asyncio.to_thread(
            rank_candidates, candidates, terms, top_k=self._top_k, simple_plurals=self._simple_plurals
        )
        return SearchResult(
            empty_query=False,
            snapshot_id=chosen,
            candidate_source=self._repository.candidate_source,
            query_words=terms.display_words(),
            regex_patterns=patterns,
            config=self.config,
            matches=matches,
        )
