from __future__ import annotations

import sqlite3
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict
from typing import Any, Protocol

from chatengine.common.http import ServiceClient, UpstreamError
from chatengine.common.models import Passage
from chatengine.ingestion.catalogue import SnapshotCatalogue
from chatengine.ingestion.confluence import ConfluenceClient
from chatengine.ingestion.crawler import ConfluenceCrawler
from chatengine.ingestion.settings import IngestionSettings, MissingConfluenceSettingsError


class SnapshotIndexer(Protocol):
    def index_snapshot(self, snapshot_id: str, passages: Sequence[Passage]) -> int: ...

    def activate(self, snapshot_id: str) -> None: ...


class RetrievalIndexer:
    """Pushes a finished snapshot to the retrieval service and makes it the live one."""

    def __init__(self, client: ServiceClient) -> None:
        self._client = client

    def index_snapshot(self, snapshot_id: str, passages: Sequence[Passage]) -> int:
        body = {"passages": [asdict(passage) for passage in passages]}
        response = self._client.request("PUT", f"/snapshots/{snapshot_id}/chunks", json=body)
        return int(response.json()["chunk_count"])

    def activate(self, snapshot_id: str) -> None:
        self._client.request("POST", f"/snapshots/{snapshot_id}/activate")


class IndexingError(RuntimeError):
    def __init__(self, reason: str) -> None:
        super().__init__(
            f"Confluence content was fetched, but index replacement failed: {reason}. Retry synchronization."
        )


class SyncCoordinator:
    def __init__(
        self,
        settings: IngestionSettings,
        catalogue: SnapshotCatalogue,
        indexer: SnapshotIndexer,
        *,
        client_factory: Callable[[IngestionSettings], ConfluenceClient] = ConfluenceClient,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._settings = settings
        self._catalogue = catalogue
        self._indexer = indexer
        self._client_factory = client_factory
        self._clock = clock
        self._lock = threading.Lock()
        self._last_result: dict[str, Any] | None = None
        self._last_finished = 0.0

    def run(self) -> dict[str, Any]:
        # Iframe restoration, reloads and several open tabs can all start a sync at once.
        # Serialise them and hand out a result that was produced moments ago.
        with self._lock:
            recent = self._clock() - self._last_finished < self._settings.sync_reuse_seconds
            if self._last_result is not None and recent:
                return {**self._last_result, "reused": True}
            result = self._sync_once()
            self._last_result = result
            self._last_finished = self._clock()
            return result

    def _sync_once(self) -> dict[str, Any]:
        missing = self._settings.missing_confluence_settings()
        if missing:
            raise MissingConfluenceSettingsError(missing)

        client = self._client_factory(self._settings)
        try:
            snapshot_id = ConfluenceCrawler(client, self._catalogue, self._settings).sync()
        finally:
            client.close()

        try:
            chunk_count = self._indexer.index_snapshot(snapshot_id, self._catalogue.passages(snapshot_id))
            self._indexer.activate(snapshot_id)
            self._catalogue.retain_only(snapshot_id)
        except UpstreamError as exc:
            raise IndexingError(exc.detail) from exc
        except (sqlite3.Error, ValueError) as exc:
            raise IndexingError(type(exc).__name__) from exc
        return {
            "snapshot_id": snapshot_id,
            "chunk_count": chunk_count,
            "vector_indexed": True,
            "reused": False,
        }
