from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Response
from pydantic import BaseModel, Field

from chatengine import __version__
from chatengine.answer.cache import ResponseCache
from chatengine.answer.ollama import ModelLockError, ModelUnavailableError, OllamaClient
from chatengine.answer.pipeline import EMPTY_QUERY_BYTES, NOT_FOUND_BYTES, AnswerPipeline, Retriever
from chatengine.answer.retrieval_client import RetrievalClient
from chatengine.answer.settings import AnswerSettings
from chatengine.common.http import AsyncServiceClient, install_internal_service
from chatengine.common.logs import configure_logging
from chatengine.common.text import load_stopwords

ERROR_STATUSES: dict[type[Exception], int] = {
    ModelLockError: 409,
    ModelUnavailableError: 503,
}


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=8000)
    snapshot_id: str | None = None
    allow_model_change: bool = False


def create_app(
    settings: AnswerSettings | None = None,
    *,
    ollama: OllamaClient | None = None,
    retriever: Retriever | None = None,
) -> FastAPI:
    settings = settings or AnswerSettings()
    configure_logging(settings.log_level)
    token = settings.internal_token.get_secret_value()
    ollama = ollama or OllamaClient(
        settings.ollama_host,
        settings.ollama_model,
        settings.model_lock_path,
        timeout=settings.ollama_timeout_seconds,
    )
    retrieval = retriever or RetrievalClient(AsyncServiceClient("retrieval", settings.retrieval_url, token))
    pipeline = AnswerPipeline(
        retrieval,
        ollama,
        load_stopwords(settings.stopwords_path),
        grounding_threshold=settings.grounding_threshold,
        cache=ResponseCache(settings.cache_path) if settings.cache_enabled else None,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        yield
        await ollama.aclose()
        if isinstance(retrieval, RetrievalClient):
            await retrieval.aclose()

    app = FastAPI(title="ChatEngine answer", version=__version__, lifespan=lifespan)
    install_internal_service(app, token, ERROR_STATUSES)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "answer",
            "category": "Backend Service",
            "model": settings.ollama_model,
        }

    @app.get("/ready")
    async def ready() -> dict[str, Any]:
        await ollama.ping()
        return {"status": "ready", "model": settings.ollama_model}

    @app.post("/ask")
    async def ask(request: AskRequest) -> Response:
        content = await pipeline.ask(
            request.question, request.snapshot_id, allow_model_change=request.allow_model_change
        )
        if content in {NOT_FOUND_BYTES, EMPTY_QUERY_BYTES}:
            return Response(content=content, media_type="text/plain; charset=utf-8")
        return Response(content=content, media_type="application/json")

    return app
