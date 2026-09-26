from __future__ import annotations

import pytest

from chatengine.retrieval.errors import SnapshotNotIndexedError, VectorStoreError
from chatengine.retrieval.query import QueryTerms
from chatengine.retrieval.repository import (
    VECTOR_DIMENSIONS,
    InMemoryChunkRepository,
    PostgresChunkRepository,
    lexical_vector,
)
from tests.factories import make_passage


def test_lexical_vector_is_deterministic_and_fixed_width() -> None:
    first = lexical_vector("SLA response target 45 minutes")
    assert first == lexical_vector("SLA response target 45 minutes")
    assert len(first.removeprefix("[").removesuffix("]").split(",")) == VECTOR_DIMENSIONS


@pytest.mark.anyio
async def test_activate_keeps_only_the_live_snapshot() -> None:
    repository = InMemoryChunkRepository()
    await repository.index_snapshot("old", [make_passage("1:1:0", "A", "alpha", snapshot_id="old")])
    await repository.index_snapshot("new", [make_passage("1:2:0", "A", "alpha", snapshot_id="new")])

    await repository.activate("new")

    assert await repository.latest_snapshot() == "new"
    assert await repository.snapshot_stats(["old", "new"]) == {"new": 1}
    with pytest.raises(SnapshotNotIndexedError):
        await repository.regex_candidates("old", QueryTerms(("alpha",)), False)


@pytest.mark.anyio
async def test_postgres_without_url_reports_unavailable() -> None:
    with pytest.raises(VectorStoreError, match="CHATENGINE_VECTOR_DATABASE_URL"):
        await PostgresChunkRepository("").latest_snapshot()
