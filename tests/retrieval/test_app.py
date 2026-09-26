from __future__ import annotations

from dataclasses import asdict

import pytest
from fastapi.testclient import TestClient

from chatengine.common.framework import EMPTY_QUERY
from chatengine.retrieval.app import create_app
from chatengine.retrieval.repository import InMemoryChunkRepository
from chatengine.retrieval.settings import RetrievalSettings
from tests.factories import make_passage


@pytest.fixture
def client() -> TestClient:
    settings = RetrievalSettings(CHATENGINE_VECTOR_DATABASE_URL="memory://")
    return TestClient(create_app(settings, repository=InMemoryChunkRepository()))


def index(client: TestClient, snapshot_id: str, *texts: str) -> None:
    passages = [
        asdict(make_passage(f"{n}:1:0", f"Page {n}", text, snapshot_id=snapshot_id))
        for n, text in enumerate(texts)
    ]
    assert client.put(f"/snapshots/{snapshot_id}/chunks", json={"passages": passages}).status_code == 200
    assert client.post(f"/snapshots/{snapshot_id}/activate").status_code == 200


def test_search_before_any_sync_is_a_conflict(client: TestClient) -> None:
    response = client.post("/search", json={"question": "SLA target"})
    assert response.status_code == 409
    assert response.json()["detail"] == "No snapshot exists. Run sync first."


def test_search_uses_the_active_snapshot(client: TestClient) -> None:
    index(client, "snap-1", "The SLA target is 45 minutes.", "Unrelated text.")

    body = client.post("/search", json={"question": "What is the SLA target?"}).json()

    assert body["snapshot_id"] == "snap-1"
    assert body["query_words"] == ["SLA", "target"]
    assert [m["passage"]["passage_id"] for m in body["matches"]] == ["0:1:0"]
    assert body["config"]["candidate_source"] == "in-memory-regex"


def test_explain_reports_patterns_and_empty_queries(client: TestClient) -> None:
    index(client, "snap-1", "The SLA target is 45 minutes.")

    explained = client.get("/explain", params={"question": "SLA target"}).json()
    empty = client.get("/explain", params={"question": "what is the"})

    assert explained["rag_framework"] == "StratIQ Deterministic Regex RAG"
    assert explained["matches"][0]["passage_id"] == "0:1:0"
    assert empty.text == EMPTY_QUERY


def test_unknown_snapshot_is_not_found(client: TestClient) -> None:
    index(client, "snap-1", "The SLA target is 45 minutes.")
    response = client.post("/search", json={"question": "SLA", "snapshot_id": "missing"})
    assert response.status_code == 404


def test_bad_advanced_regex_is_rejected(client: TestClient) -> None:
    index(client, "snap-1", "a" * 100_000 + "!")
    response = client.post("/search", json={"question": "re:(a+)+$"})
    assert response.status_code == 422


def test_stats_reports_indexed_chunk_counts(client: TestClient) -> None:
    index(client, "snap-1", "one", "two")
    response = client.get("/snapshots/stats", params=[("snapshot_id", "snap-1"), ("snapshot_id", "gone")])
    assert response.json() == {"snap-1": 2}
