from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import Depends, FastAPI, Request, Response
from fastapi.responses import JSONResponse

from chatengine import __version__
from chatengine.common.framework import framework_manifest
from chatengine.common.http import (
    AsyncServiceClient,
    UpstreamError,
    install_error_mapping,
    install_request_ids,
)
from chatengine.common.logs import configure_logging
from chatengine.gateway.auth import portal_session_guard
from chatengine.gateway.settings import GatewaySettings

PROBE_TIMEOUT_SECONDS = 5.0


def _relay(upstream: httpx.Response) -> Response:
    return Response(
        content=upstream.content,
        status_code=upstream.status_code,
        media_type=upstream.headers.get("content-type"),
    )


async def _probe(client: AsyncServiceClient, path: str) -> dict[str, Any] | None:
    try:
        response = await client.request("GET", path, timeout=PROBE_TIMEOUT_SECONDS)
    except UpstreamError:
        return None
    body = response.json()
    return body if isinstance(body, dict) else None


def create_app(
    settings: GatewaySettings | None = None,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    settings = settings or GatewaySettings()
    configure_logging(settings.log_level)
    token = settings.internal_token.get_secret_value()
    ingestion = AsyncServiceClient("ingestion", settings.ingestion_url, token, transport=transport)
    retrieval = AsyncServiceClient("retrieval", settings.retrieval_url, token, transport=transport)
    answer = AsyncServiceClient("answer", settings.answer_url, token, transport=transport)
    portal = httpx.AsyncClient(transport=transport)
    require_session = Depends(
        portal_session_guard(settings.auth_required, settings.portal_session_url, portal)
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        yield
        await asyncio.gather(ingestion.aclose(), retrieval.aclose(), answer.aclose(), portal.aclose())

    app = FastAPI(title="StratIQ ChatEngine", version=__version__, lifespan=lifespan)
    install_request_ids(app)
    install_error_mapping(app, {})

    @app.get("/", include_in_schema=False)
    async def service_info() -> dict[str, str]:
        return {"service": "gateway", "category": "Backend Service", "status": "ok"}

    @app.get("/health")
    async def health() -> dict[str, Any]:
        ingestion_health, retrieval_health, answer_health = await asyncio.gather(
            _probe(ingestion, "/health"), _probe(retrieval, "/health"), _probe(answer, "/health")
        )
        services = {"ingestion": ingestion_health, "retrieval": retrieval_health, "answer": answer_health}
        return {
            "status": "ok" if all(services.values()) else "degraded",
            "service": "gateway",
            "category": "Backend Service",
            "rag_framework": framework_manifest(),
            "latest_snapshot": (ingestion_health or {}).get("latest_snapshot"),
            "model": (answer_health or {}).get("model"),
            "confluence_configured": bool((ingestion_health or {}).get("confluence_configured")),
            "vector_database_configured": bool((retrieval_health or {}).get("vector_database_configured")),
            "services": {name: "ok" if body else "unavailable" for name, body in services.items()},
        }

    @app.get("/ready")
    async def ready() -> JSONResponse:
        results = await asyncio.gather(
            _probe(ingestion, "/ready"), _probe(retrieval, "/ready"), _probe(answer, "/ready")
        )
        checks = dict(zip(("ingestion", "retrieval", "answer"), results, strict=True))
        body = {
            "status": "ready" if all(results) else "unavailable",
            "rag_framework": framework_manifest(),
            "services": checks,
        }
        return JSONResponse(body, status_code=200 if all(results) else 503)

    @app.get("/rag/manifest")
    async def rag_manifest() -> dict[str, Any]:
        """Describe the active pipeline without exposing content or configuration secrets."""
        return framework_manifest()

    @app.get("/services")
    async def services() -> dict[str, list[dict[str, str]]]:
        """Publish the independently deployable microservice catalogue."""
        return {
            "Frontend Services": [{"name": "frontend", "type": "Micro UI"}],
            "Backend Services": [
                {"name": "gateway", "type": "Async API"},
                {"name": "ingestion", "type": "Async API"},
                {"name": "retrieval", "type": "Async API"},
                {"name": "answer", "type": "Async API"},
            ],
        }

    @app.get("/snapshots", dependencies=[require_session])
    async def snapshots() -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = (await ingestion.request("GET", "/snapshots")).json()
        ids = [row["snapshot_id"] for row in rows]
        stats: dict[str, int] = (
            await retrieval.request("GET", "/snapshots/stats", params={"snapshot_id": ids})
        ).json()
        return [
            {
                **row,
                "vector_indexed": row["snapshot_id"] in stats,
                "chunk_count": stats.get(row["snapshot_id"], 0),
            }
            for row in rows
        ]

    @app.post("/sync", dependencies=[require_session])
    async def sync() -> Response:
        return _relay(await ingestion.request("POST", "/sync", timeout=settings.sync_timeout_seconds))

    @app.post("/ask", dependencies=[require_session])
    async def ask(request: Request) -> Response:
        upstream = await answer.request(
            "POST",
            "/ask",
            content=await request.body(),
            headers={"Content-Type": request.headers.get("content-type", "application/json")},
            timeout=settings.ask_timeout_seconds,
        )
        return _relay(upstream)

    @app.get("/explain", dependencies=[require_session])
    async def explain(request: Request) -> Response:
        return _relay(
            await retrieval.request("GET", "/explain", params=list(request.query_params.multi_items()))
        )

    return app
