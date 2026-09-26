from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Query
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from chatengine import __version__
from chatengine.common.framework import EMPTY_QUERY, FRAMEWORK_NAME, FRAMEWORK_VERSION
from chatengine.common.http import install_internal_service
from chatengine.common.logs import configure_logging
from chatengine.common.models import Passage, SearchResult
from chatengine.common.text import load_stopwords
from chatengine.retrieval.errors import (
    NoSnapshotError,
    QueryRejectedError,
    SnapshotNotIndexedError,
    VectorStoreError,
)
from chatengine.retrieval.repository import ChunkRepository, build_repository
from chatengine.retrieval.service import SearchService
from chatengine.retrieval.settings import RetrievalSettings

ERROR_STATUSES: dict[type[Exception], int] = {
    NoSnapshotError: 409,
    SnapshotNotIndexedError: 404,
    QueryRejectedError: 422,
    VectorStoreError: 503,
}


class SearchRequest(BaseModel):
    question: str = Field(min_length=1, max_length=8000)
    snapshot_id: str | None = None


class IndexRequest(BaseModel):
    passages: list[Passage]


def create_app(
    settings: RetrievalSettings | None = None, *, repository: ChunkRepository | None = None
) -> FastAPI:
    settings = settings or RetrievalSettings()
    configure_logging(settings.log_level)
    database_url = settings.vector_database_url.get_secret_value()
    chunks = repository or build_repository(database_url)
    search = SearchService(
        chunks,
        load_stopwords(settings.stopwords_path),
        top_k=settings.top_k,
        simple_plurals=settings.match_simple_plurals,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        yield
        await chunks.close()

    app = FastAPI(title="ChatEngine retrieval", version=__version__, lifespan=lifespan)
    install_internal_service(app, settings.internal_token.get_secret_value(), ERROR_STATUSES)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "retrieval",
            "category": "Backend Service",
            "vector_database_configured": bool(database_url),
        }

    @app.get("/ready")
    async def ready() -> dict[str, Any]:
        return {"status": "ready", "vector_database": await chunks.ready()}

    @app.post("/search")
    async def run_search(request: SearchRequest) -> SearchResult:
        return await search.search(request.question, request.snapshot_id)

    @app.get("/explain", response_model=None)
    async def explain(
        question: str = Query(min_length=1, max_length=8000), snapshot_id: str | None = None
    ) -> dict[str, Any] | PlainTextResponse:
        result = await search.search(question, snapshot_id)
        if result.empty_query:
            return PlainTextResponse(EMPTY_QUERY)
        return {
            "rag_framework": FRAMEWORK_NAME,
            "rag_framework_version": FRAMEWORK_VERSION,
            "snapshot_id": result.snapshot_id,
            "candidate_source": result.candidate_source,
            "query_words": result.query_words,
            "regex_patterns": result.regex_patterns,
            "matches": [match.metadata() for match in result.matches],
        }

    @app.get("/snapshots/active")
    async def active_snapshot() -> dict[str, str | None]:
        return {"snapshot_id": await chunks.latest_snapshot()}

    @app.get("/snapshots/stats")
    async def snapshot_stats(snapshot_id: list[str] = Query(default=[])) -> dict[str, int]:
        return await chunks.snapshot_stats(snapshot_id)

    @app.put("/snapshots/{snapshot_id}/chunks")
    async def index_snapshot(snapshot_id: str, request: IndexRequest) -> dict[str, Any]:
        count = await chunks.index_snapshot(snapshot_id, request.passages)
        return {"snapshot_id": snapshot_id, "chunk_count": count}

    @app.post("/snapshots/{snapshot_id}/activate")
    async def activate(snapshot_id: str) -> dict[str, str]:
        await chunks.activate(snapshot_id)
        return {"snapshot_id": snapshot_id, "status": "active"}

    return app
