from __future__ import annotations

import httpx
from fastapi.testclient import TestClient

from chatengine.frontend.app import create_app
from chatengine.frontend.settings import FrontendSettings


def frontend(requests: list[httpx.Request]) -> TestClient:
    def gateway(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path == "/snapshots":
            return httpx.Response(200, json=[{"snapshot_id": "s1"}])
        if request.url.path == "/ready":
            return httpx.Response(200, json={"status": "ready"})
        return httpx.Response(404, json={"detail": "Not Found"})

    settings = FrontendSettings(CHATENGINE_GATEWAY_URL="http://gateway.test")
    return TestClient(create_app(settings, transport=httpx.MockTransport(gateway)))


def test_micro_ui_is_served_without_caching() -> None:
    with frontend([]) as client:
        response = client.get("/")

    assert response.status_code == 200
    assert response.headers["Cache-Control"].startswith("no-store")
    assert "<title>StratIQ ChatEngine</title>" in response.text


def test_api_proxy_forwards_auth_query_and_request_id() -> None:
    requests: list[httpx.Request] = []
    with frontend(requests) as client:
        response = client.get(
            "/api/snapshots?kind=active",
            headers={"Authorization": "Bearer signed-token", "X-Request-ID": "browser-request"},
        )

    assert response.json() == [{"snapshot_id": "s1"}]
    assert requests[0].url == "http://gateway.test/snapshots?kind=active"
    assert requests[0].headers["Authorization"] == "Bearer signed-token"
    assert requests[0].headers["X-Request-ID"] == "browser-request"


def test_frontend_health_declares_service_category() -> None:
    with frontend([]) as client:
        body = client.get("/health").json()

    assert body == {"status": "ok", "service": "frontend", "category": "Frontend Service"}
