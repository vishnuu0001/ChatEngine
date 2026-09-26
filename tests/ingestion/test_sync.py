from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from chatengine.common.http import UpstreamError
from chatengine.common.models import Passage
from chatengine.ingestion.app import create_app
from chatengine.ingestion.catalogue import SnapshotCatalogue
from chatengine.ingestion.crawler import ConfluenceCrawler
from chatengine.ingestion.settings import IngestionSettings, MissingConfluenceSettingsError
from chatengine.ingestion.sync import IndexingError, SyncCoordinator
from tests.factories import make_page
from tests.ingestion.conftest import ingestion_settings


class RecordingIndexer:
    def __init__(self, fail_with: Exception | None = None) -> None:
        self.indexed: list[tuple[str, int]] = []
        self.activated: list[str] = []
        self._fail_with = fail_with

    def index_snapshot(self, snapshot_id: str, passages: Sequence[Passage]) -> int:
        if self._fail_with:
            raise self._fail_with
        self.indexed.append((snapshot_id, len(passages)))
        return len(passages)

    def activate(self, snapshot_id: str) -> None:
        self.activated.append(snapshot_id)


class StubClient:
    def close(self) -> None:
        pass


@pytest.fixture
def fake_crawl(monkeypatch: pytest.MonkeyPatch, catalogue: SnapshotCatalogue) -> list[str]:
    """Replace the Confluence crawl with a one-page snapshot and record each run."""
    runs: list[str] = []

    def sync(_crawler: ConfluenceCrawler) -> str:
        snapshot_id = catalogue.save_snapshot(
            [make_page("10", "SLA", "The SLA target is 45 minutes.")], "425985", []
        )
        runs.append(snapshot_id)
        return snapshot_id

    monkeypatch.setattr(ConfluenceCrawler, "sync", sync)
    return runs


def coordinator(
    settings: IngestionSettings, catalogue: SnapshotCatalogue, indexer: RecordingIndexer, clock: list[float]
) -> SyncCoordinator:
    return SyncCoordinator(
        settings, catalogue, indexer, client_factory=lambda _: StubClient(), clock=lambda: clock[0]
    )


def test_sync_indexes_activates_and_reuses_recent_result(
    tmp_path: Path, catalogue: SnapshotCatalogue, fake_crawl: list[str]
) -> None:
    indexer = RecordingIndexer()
    clock = [100.0]
    sync = coordinator(ingestion_settings(tmp_path), catalogue, indexer, clock)

    first = sync.run()
    second = sync.run()
    clock[0] += 31
    third = sync.run()

    assert first["reused"] is False and first["chunk_count"] == 1
    assert second == {**first, "reused": True}
    assert third["reused"] is False
    assert len(fake_crawl) == 2
    assert indexer.activated == [first["snapshot_id"], first["snapshot_id"]]


def test_missing_confluence_settings_are_named(tmp_path: Path, catalogue: SnapshotCatalogue) -> None:
    settings = ingestion_settings(tmp_path, CONFLUENCE_EMAIL="", CONFLUENCE_API_TOKEN="")
    with pytest.raises(MissingConfluenceSettingsError) as error:
        coordinator(settings, catalogue, RecordingIndexer(), [0.0]).run()
    assert error.value.names == ["CONFLUENCE_EMAIL", "CONFLUENCE_API_TOKEN"]


def test_retrieval_failure_is_reported_as_indexing_error(
    tmp_path: Path, catalogue: SnapshotCatalogue, fake_crawl: list[str]
) -> None:
    indexer = RecordingIndexer(
        fail_with=UpstreamError("retrieval", 503, "Vector database is unavailable: OSError")
    )
    with pytest.raises(IndexingError, match="Vector database is unavailable"):
        coordinator(ingestion_settings(tmp_path), catalogue, indexer, [0.0]).run()


def test_sync_endpoint_without_credentials_returns_actionable_503(tmp_path: Path) -> None:
    settings = ingestion_settings(tmp_path, CONFLUENCE_EMAIL="", CONFLUENCE_API_TOKEN="")
    client = TestClient(create_app(settings, indexer=RecordingIndexer()))

    response = client.post("/sync")

    assert response.status_code == 503
    assert "CONFLUENCE_EMAIL" in response.json()["detail"]
    assert "CONFLUENCE_API_TOKEN" in response.json()["detail"]


def test_health_reports_configuration_without_disclosing_values(tmp_path: Path) -> None:
    settings = ingestion_settings(tmp_path, CONFLUENCE_API_TOKEN="secret-token")
    response = TestClient(create_app(settings, indexer=RecordingIndexer())).get("/health")

    assert response.json()["confluence_configured"] is True
    assert "secret-token" not in response.text


def test_unknown_page_returns_404(tmp_path: Path) -> None:
    client = TestClient(create_app(ingestion_settings(tmp_path), indexer=RecordingIndexer()))
    assert client.get("/snapshots/none/pages/10").status_code == 404


def test_internal_token_is_enforced_except_on_probes(tmp_path: Path) -> None:
    settings = ingestion_settings(tmp_path, CHATENGINE_INTERNAL_TOKEN="shared-secret")
    client = TestClient(create_app(settings, indexer=RecordingIndexer()))

    assert client.get("/health").status_code == 200
    assert client.get("/snapshots").status_code == 401
    assert client.get("/snapshots", headers={"X-Internal-Token": "shared-secret"}).status_code == 200
