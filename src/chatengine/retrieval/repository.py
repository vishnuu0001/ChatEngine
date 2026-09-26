"""Chunk storage for the retrieval service.

Retrieval runs whole-word regular expressions inside PostgreSQL. The pgvector column holds
a deterministic lexical fingerprint so the chunk table stays a standard pgvector store, but
similarity search is never used to pick passages.
"""

from __future__ import annotations

import asyncio
import hashlib
import math
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Protocol

import asyncpg

from chatengine.common.models import Passage
from chatengine.common.text import TOKEN_RE
from chatengine.retrieval.errors import QueryRejectedError, SnapshotNotIndexedError, VectorStoreError
from chatengine.retrieval.query import QueryTerms
from chatengine.retrieval.ranking import compile_terms, minimum_matches

VECTOR_DIMENSIONS = 64
REGEX_STATEMENT_TIMEOUT = "2000ms"
MEMORY_URL = "memory://"

SCHEMA_SQL = f"""
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;
CREATE SCHEMA IF NOT EXISTS chatengine;
CREATE TABLE IF NOT EXISTS chatengine.snapshots (
  snapshot_id text PRIMARY KEY,
  chunk_count integer NOT NULL,
  indexed_at timestamptz NOT NULL
);
CREATE TABLE IF NOT EXISTS chatengine.chunks (
  snapshot_id text NOT NULL REFERENCES chatengine.snapshots(snapshot_id) ON DELETE CASCADE,
  passage_id text NOT NULL,
  page_id text NOT NULL,
  page_title text NOT NULL,
  page_version integer NOT NULL,
  page_url text NOT NULL,
  ancestor_path text NOT NULL,
  heading_path text NOT NULL,
  ordinal integer NOT NULL,
  text text NOT NULL,
  sha256 text NOT NULL,
  search_text text NOT NULL,
  lexical_vector vector({VECTOR_DIMENSIONS}) NOT NULL,
  PRIMARY KEY (snapshot_id, passage_id)
);
CREATE INDEX IF NOT EXISTS ix_chatengine_chunks_snapshot_order
  ON chatengine.chunks(snapshot_id, lower(page_title), page_id, ordinal);
CREATE INDEX IF NOT EXISTS ix_chatengine_chunks_search_trgm
  ON chatengine.chunks USING gin(search_text gin_trgm_ops);
CREATE INDEX IF NOT EXISTS ix_chatengine_chunks_lexical_hnsw
  ON chatengine.chunks USING hnsw(lexical_vector vector_cosine_ops);
"""

PASSAGE_COLUMNS = (
    "snapshot_id,passage_id,page_id,page_title,page_version,page_url,"
    "ancestor_path,heading_path,ordinal,text,sha256"
)


class ChunkRepository(Protocol):
    candidate_source: str

    async def ready(self) -> dict[str, Any]: ...

    async def latest_snapshot(self) -> str | None: ...

    async def index_snapshot(self, snapshot_id: str, passages: Sequence[Passage]) -> int: ...

    async def activate(self, snapshot_id: str) -> None: ...

    async def regex_candidates(
        self, snapshot_id: str, terms: QueryTerms, simple_plurals: bool
    ) -> list[Passage]: ...

    async def snapshot_stats(self, snapshot_ids: Sequence[str]) -> dict[str, int]: ...

    async def close(self) -> None: ...


def build_repository(database_url: str) -> ChunkRepository:
    if database_url == MEMORY_URL:
        return InMemoryChunkRepository()
    return PostgresChunkRepository(database_url)


def search_text(passage: Passage) -> str:
    return "\n".join((passage.page_title, passage.heading_path, passage.ancestor_path, passage.text))


def lexical_vector(text: str) -> str:
    """Signed feature hashing of the tokens, normalised to unit length."""
    values = [0.0] * VECTOR_DIMENSIONS
    for token in TOKEN_RE.findall(text.casefold()):
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "big") % VECTOR_DIMENSIONS
        values[index] += 1.0 if digest[4] & 1 else -1.0
    magnitude = math.sqrt(sum(value * value for value in values)) or 1.0
    return "[" + ",".join(f"{value / magnitude:.9f}" for value in values) + "]"


def _regex_filter(terms: QueryTerms, simple_plurals: bool) -> tuple[list[str], int]:
    if terms.advanced_pattern is not None:
        return [terms.advanced_pattern], 1
    patterns = [item.display_pattern for item in compile_terms(terms, simple_plurals)]
    return patterns, minimum_matches(len(patterns))


class PostgresChunkRepository:
    candidate_source = "postgresql-pgvector-regex"

    def __init__(self, database_url: str) -> None:
        self._dsn = database_url.replace("postgresql+asyncpg://", "postgresql://", 1)
        self._pool: asyncpg.Pool | None = None
        self._pool_lock = asyncio.Lock()

    async def _get_pool(self) -> asyncpg.Pool:
        if not self._dsn:
            raise VectorStoreError("CHATENGINE_VECTOR_DATABASE_URL is required.")
        async with self._pool_lock:
            if self._pool is None:
                pool = await asyncpg.create_pool(self._dsn, min_size=1, max_size=5, command_timeout=30)
                async with pool.acquire() as connection:
                    await connection.execute(SCHEMA_SQL)
                self._pool = pool
        return self._pool

    @asynccontextmanager
    async def _connection(self) -> AsyncIterator[asyncpg.Connection]:
        try:
            pool = await self._get_pool()
            async with pool.acquire() as connection:
                yield connection
        except (OSError, asyncio.TimeoutError, asyncpg.PostgresError, asyncpg.InterfaceError) as exc:
            raise VectorStoreError(f"Vector database is unavailable: {type(exc).__name__}") from exc

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None

    async def ready(self) -> dict[str, Any]:
        async with self._connection() as connection:
            version = await connection.fetchval("SELECT extversion FROM pg_extension WHERE extname='vector'")
            count = await connection.fetchval("SELECT count(*) FROM chatengine.chunks")
        return {
            "status": "ready",
            "engine": "PostgreSQL/pgvector",
            "vector_extension": version,
            "chunks": count,
        }

    async def latest_snapshot(self) -> str | None:
        async with self._connection() as connection:
            value = await connection.fetchval(
                """SELECT snapshot_id FROM chatengine.snapshots
                   ORDER BY indexed_at DESC, snapshot_id DESC LIMIT 1"""
            )
        return str(value) if value is not None else None

    async def index_snapshot(self, snapshot_id: str, passages: Sequence[Passage]) -> int:
        rows = []
        for passage in sorted(passages, key=lambda p: p.passage_id):
            text = search_text(passage)
            rows.append(
                (
                    snapshot_id,
                    passage.passage_id,
                    passage.page_id,
                    passage.page_title,
                    passage.page_version,
                    passage.page_url,
                    passage.ancestor_path,
                    passage.heading_path,
                    passage.ordinal,
                    passage.text,
                    passage.sha256,
                    text,
                    lexical_vector(text),
                )
            )
        async with self._connection() as connection, connection.transaction():
            await connection.execute("DELETE FROM chatengine.snapshots WHERE snapshot_id=$1", snapshot_id)
            await connection.execute(
                "INSERT INTO chatengine.snapshots(snapshot_id,chunk_count,indexed_at) VALUES($1,$2,$3)",
                snapshot_id,
                len(rows),
                datetime.now(timezone.utc),
            )
            if rows:
                await connection.executemany(
                    f"""INSERT INTO chatengine.chunks({PASSAGE_COLUMNS},search_text,lexical_vector)
                        VALUES($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13::vector)""",
                    rows,
                )
        return len(rows)

    async def activate(self, snapshot_id: str) -> None:
        async with self._connection() as connection, connection.transaction():
            exists = await connection.fetchval(
                "SELECT EXISTS(SELECT 1 FROM chatengine.snapshots WHERE snapshot_id=$1)", snapshot_id
            )
            if not exists:
                raise SnapshotNotIndexedError(snapshot_id)
            await connection.execute("DELETE FROM chatengine.snapshots WHERE snapshot_id<>$1", snapshot_id)

    async def regex_candidates(
        self, snapshot_id: str, terms: QueryTerms, simple_plurals: bool
    ) -> list[Passage]:
        patterns, minimum = _regex_filter(terms, simple_plurals)
        async with self._connection() as connection:
            indexed = await connection.fetchval(
                "SELECT EXISTS(SELECT 1 FROM chatengine.snapshots WHERE snapshot_id=$1)", snapshot_id
            )
            if not indexed:
                raise SnapshotNotIndexedError(snapshot_id)
            if not patterns:
                return []
            hits = " + ".join(
                f"CASE WHEN search_text ~* ${index + 2} THEN 1 ELSE 0 END" for index in range(len(patterns))
            )
            sql = f"""
                SELECT {PASSAGE_COLUMNS}
                FROM chatengine.chunks
                WHERE snapshot_id=$1 AND ({hits}) >= ${len(patterns) + 2}
                ORDER BY lower(page_title),page_id,ordinal
            """
            try:
                async with connection.transaction():
                    await connection.execute(f"SET LOCAL statement_timeout = '{REGEX_STATEMENT_TIMEOUT}'")
                    rows = await connection.fetch(sql, snapshot_id, *patterns, minimum)
            except (asyncpg.PostgresError, asyncio.TimeoutError) as exc:
                # Invalid or runaway user patterns land here; report them as a bad query.
                raise QueryRejectedError(
                    f"Vector database regex search failed safely: {type(exc).__name__}"
                ) from exc
        return [Passage(**dict(row)) for row in rows]

    async def snapshot_stats(self, snapshot_ids: Sequence[str]) -> dict[str, int]:
        if not snapshot_ids:
            return {}
        async with self._connection() as connection:
            rows = await connection.fetch(
                "SELECT snapshot_id,chunk_count FROM chatengine.snapshots WHERE snapshot_id=ANY($1::text[])",
                list(snapshot_ids),
            )
        return {row["snapshot_id"]: row["chunk_count"] for row in rows}


class InMemoryChunkRepository:
    """Holds chunks in process memory. Filtering is left entirely to the Python ranker."""

    candidate_source = "in-memory-regex"

    def __init__(self) -> None:
        self._snapshots: dict[str, list[Passage]] = {}

    async def ready(self) -> dict[str, Any]:
        chunks = sum(len(passages) for passages in self._snapshots.values())
        return {"status": "ready", "engine": "in-memory", "chunks": chunks}

    async def latest_snapshot(self) -> str | None:
        return next(reversed(self._snapshots), None)

    async def index_snapshot(self, snapshot_id: str, passages: Sequence[Passage]) -> int:
        self._snapshots.pop(snapshot_id, None)
        self._snapshots[snapshot_id] = sorted(passages, key=lambda p: p.passage_id)
        return len(passages)

    async def activate(self, snapshot_id: str) -> None:
        if snapshot_id not in self._snapshots:
            raise SnapshotNotIndexedError(snapshot_id)
        self._snapshots = {snapshot_id: self._snapshots[snapshot_id]}

    async def regex_candidates(
        self, snapshot_id: str, terms: QueryTerms, simple_plurals: bool
    ) -> list[Passage]:
        if snapshot_id not in self._snapshots:
            raise SnapshotNotIndexedError(snapshot_id)
        return list(self._snapshots[snapshot_id])

    async def snapshot_stats(self, snapshot_ids: Sequence[str]) -> dict[str, int]:
        return {sid: len(self._snapshots[sid]) for sid in snapshot_ids if sid in self._snapshots}

    async def close(self) -> None:
        self._snapshots.clear()
