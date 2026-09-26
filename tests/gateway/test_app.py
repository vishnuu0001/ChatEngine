from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from chatengine.gateway.app import create_app
from chatengine.gateway.settings import GatewaySettings

PORTAL = "http://portal.test/api/auth/session"
BEARER = {"Authorization": "Bearer signed-token"}


class Upstreams:
    """Plays the portal and the three internal services behind one mock transport."""

    def __init__(self) -> None:
        self.portal_user: dict[str, Any] = {"role": "user", "apps": ["CHATENGINE"]}
        self.down: set[str] = set()
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        host, path = request.url.host, request.url.path
        if host in self.down:
            raise httpx.ConnectError("refused", request=request)
        if host == "portal.test":
            return httpx.Response(200, json={"user": self.portal_user})
        routes = {
            ("ingestion.test", "/health"): {
                "status": "ok",
                "confluence_configured": True,
                "latest_snapshot": "s1",
            },
            ("retrieval.test", "/health"): {"status": "ok", "vector_database_configured": True},
            ("answer.test", "/health"): {"status": "ok", "model": "qwen3.5:9b"},
            ("ingestion.test", "/snapshots"): [{"snapshot_id": "s1", "page_count": 3}],
            ("retrieval.test", "/snapshots/stats"): {"s1": 12},
            ("ingestion.test", "/sync"): {"snapshot_id": "s1", "chunk_count": 12, "reused": False},
        }
        if (host, path) in routes:
            return httpx.Response(200, json=routes[(host, path)])
        if (host, path) == ("answer.test", "/ask"):
            question = json.loads(request.content)["question"]
            if question == "missing":
                return httpx.Response(200, text="Not found in the Confluence content.")
            return httpx.Response(409, json={"detail": "Ollama model digest differs from model.lock."})
        return httpx.Response(404, json={"detail": "Not Found"})


@pytest.fixture
def upstreams() -> Upstreams:
    return Upstreams()


def gateway(upstreams: Upstreams, auth_required: bool = True) -> TestClient:
    settings = GatewaySettings(
        CHATENGINE_AUTH_REQUIRED=auth_required,
        CHATENGINE_PORTAL_SESSION_URL=PORTAL,
        CHATENGINE_INGESTION_URL="http://ingestion.test",
        CHATENGINE_RETRIEVAL_URL="http://retrieval.test",
        CHATENGINE_ANSWER_URL="http://answer.test",
        CHATENGINE_INTERNAL_TOKEN="shared-secret",
    )
    return TestClient(create_app(settings, transport=httpx.MockTransport(upstreams)))


def test_data_endpoints_require_a_portal_token(upstreams: Upstreams) -> None:
    response = gateway(upstreams).get("/snapshots")
    assert response.status_code == 401
    assert upstreams.requests == []


def test_portal_user_without_chatengine_permission_is_forbidden(upstreams: Upstreams) -> None:
    upstreams.portal_user = {"role": "user", "apps": ["DPP"]}
    assert gateway(upstreams).get("/snapshots", headers=BEARER).status_code == 403


def test_unreachable_portal_is_reported_as_unavailable(upstreams: Upstreams) -> None:
    upstreams.down.add("portal.test")
    assert gateway(upstreams).get("/snapshots", headers=BEARER).status_code == 503


def test_snapshots_combine_catalogue_and_index_stats(upstreams: Upstreams) -> None:
    response = gateway(upstreams).get("/snapshots", headers=BEARER)

    assert response.json() == [
        {"snapshot_id": "s1", "page_count": 3, "vector_indexed": True, "chunk_count": 12}
    ]
    internal = [r for r in upstreams.requests if r.url.host != "portal.test"]
    assert all(r.headers["X-Internal-Token"] == "shared-secret" for r in internal)
    assert len({r.headers["X-Request-ID"] for r in internal}) == 1


def test_health_degrades_when_a_service_is_down(upstreams: Upstreams) -> None:
    upstreams.down.add("answer.test")

    body = gateway(upstreams, auth_required=False).get("/health").json()

    assert body["status"] == "degraded"
    assert body["services"] == {"ingestion": "ok", "retrieval": "ok", "answer": "unavailable"}
    assert body["confluence_configured"] is True
    assert body["latest_snapshot"] == "s1"
    assert body["model"] is None
    assert "shared-secret" not in json.dumps(body)


def test_ask_relays_plain_text_and_upstream_errors(upstreams: Upstreams) -> None:
    client = gateway(upstreams, auth_required=False)

    not_found = client.post("/ask", json={"question": "missing"})
    conflict = client.post("/ask", json={"question": "anything"})

    assert not_found.text == "Not found in the Confluence content."
    assert not_found.headers["content-type"].startswith("text/plain")
    assert conflict.status_code == 409
    assert conflict.json() == {"detail": "Ollama model digest differs from model.lock."}


def test_unreachable_service_returns_503(upstreams: Upstreams) -> None:
    upstreams.down.add("ingestion.test")
    response = gateway(upstreams, auth_required=False).post("/sync")
    assert response.status_code == 503
    assert response.json()["detail"] == "The ingestion service is unavailable."


def test_gateway_identifies_as_a_backend_api(upstreams: Upstreams) -> None:
    response = gateway(upstreams).get("/")
    assert response.status_code == 200
    assert response.json() == {"service": "gateway", "category": "Backend Service", "status": "ok"}


def test_service_catalogue_separates_frontend_and_backend(upstreams: Upstreams) -> None:
    body = gateway(upstreams).get("/services").json()
    assert body["Frontend Services"] == [{"name": "frontend", "type": "Micro UI"}]
    assert {service["name"] for service in body["Backend Services"]} == {
        "gateway",
        "ingestion",
        "retrieval",
        "answer",
    }
