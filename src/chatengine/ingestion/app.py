from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException

from chatengine import __version__
from chatengine.common.http import ServiceClient, install_internal_service
from chatengine.common.logs import configure_logging
from chatengine.ingestion.catalogue import SnapshotCatalogue
from chatengine.ingestion.confluence import ConfluenceClient, ConfluencePermissionError
from chatengine.ingestion.settings import IngestionSettings, MissingConfluenceSettingsError
from chatengine.ingestion.sync import IndexingError, RetrievalIndexer, SnapshotIndexer, SyncCoordinator

LOG = logging.getLogger(__name__)
INDEX_TIMEOUT_SECONDS = 300.0


def create_app(
    settings: IngestionSettings | None = None,
    *,
    catalogue: SnapshotCatalogue | None = None,
    indexer: SnapshotIndexer | None = None,
    client_factory: Callable[[IngestionSettings], ConfluenceClient] = ConfluenceClient,
) -> FastAPI:
    settings = settings or IngestionSettings()
    configure_logging(settings.log_level)
    token = settings.internal_token.get_secret_value()
    catalogue = catalogue or SnapshotCatalogue(settings.database_path)
    if indexer is None:
        retrieval = ServiceClient("retrieval", settings.retrieval_url, token, timeout=INDEX_TIMEOUT_SECONDS)
        indexer = RetrievalIndexer(retrieval)
    coordinator = SyncCoordinator(settings, catalogue, indexer, client_factory=client_factory)

    app = FastAPI(title="ChatEngine ingestion", version=__version__)
    install_internal_service(app, token, {})

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "ingestion",
            "category": "Backend Service",
            "confluence_configured": not settings.missing_confluence_settings(),
            "latest_snapshot": await asyncio.to_thread(catalogue.latest_snapshot),
        }

    @app.get("/ready")
    async def ready() -> dict[str, Any]:
        return {"status": "ready", "latest_snapshot": await asyncio.to_thread(catalogue.latest_snapshot)}

    @app.post("/sync")
    async def sync() -> dict[str, Any]:
        try:
            return await asyncio.to_thread(coordinator.run)
        except Exception as exc:
            raise _sync_failure(exc, settings) from exc

    @app.get("/snapshots")
    async def snapshots() -> list[dict[str, Any]]:
        return await asyncio.to_thread(catalogue.snapshots)

    @app.get("/snapshots/{snapshot_id}/pages/{page_id}")
    async def page(snapshot_id: str, page_id: str) -> dict[str, Any]:
        found = await asyncio.to_thread(catalogue.page, snapshot_id, page_id)
        if found is None:
            raise HTTPException(status_code=404, detail=f"Page {page_id} is not in snapshot {snapshot_id}.")
        return found

    return app


def _sync_failure(exc: Exception, settings: IngestionSettings) -> HTTPException:
    if isinstance(exc, MissingConfluenceSettingsError):
        return HTTPException(
            status_code=503,
            detail=(
                f"Confluence sync is not configured on this service. Set {', '.join(exc.names)} "
                "for the ChatEngine service account, then restart ChatEngine."
            ),
        )
    if isinstance(exc, ConfluencePermissionError):
        return HTTPException(status_code=403, detail=str(exc))
    if isinstance(exc, IndexingError):
        return HTTPException(status_code=503, detail=str(exc))
    if isinstance(exc, httpx.HTTPStatusError):
        if exc.response.status_code == 404:
            return HTTPException(
                status_code=404,
                detail=(
                    f"Confluence root folder {settings.confluence_root_folder_id} was not found "
                    "or is not visible to the configured account."
                ),
            )
        return HTTPException(
            status_code=502, detail=f"Confluence returned HTTP {exc.response.status_code} during sync."
        )
    if isinstance(exc, httpx.HTTPError):
        return HTTPException(status_code=502, detail="ChatEngine could not reach Confluence.")
    LOG.error("Confluence sync failed", exc_info=exc)
    return HTTPException(status_code=502, detail="Confluence sync failed unexpectedly.")
