from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from chatengine import __version__
from chatengine.common.http import (
    AsyncServiceClient,
    CallNext,
    install_error_mapping,
    install_request_ids,
)
from chatengine.common.logs import configure_logging
from chatengine.frontend.settings import FrontendSettings

STATIC_DIR = Path(__file__).parent / "static"
NO_STORE_HEADERS = {
    "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
    "Pragma": "no-cache",
    "Expires": "0",
}
PROXY_HEADERS = frozenset({"authorization", "content-type", "accept"})


def _relay(upstream: httpx.Response) -> Response:
    headers = {
        name: value
        for name, value in upstream.headers.items()
        if name.lower() in {"content-type", "x-request-id"}
    }
    return Response(content=upstream.content, status_code=upstream.status_code, headers=headers)


def create_app(
    settings: FrontendSettings | None = None,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    settings = settings or FrontendSettings()
    configure_logging(settings.log_level)
    gateway = AsyncServiceClient(
        "gateway", settings.gateway_url, timeout=settings.api_timeout_seconds, transport=transport
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        yield
        await gateway.aclose()

    app = FastAPI(title="StratIQ ChatEngine Micro UI", version=__version__, lifespan=lifespan)
    install_request_ids(app)
    install_error_mapping(app, {})
    app.mount("/assets", StaticFiles(directory=STATIC_DIR), name="assets")

    @app.middleware("http")
    async def prevent_stale_ui_cache(request: Request, call_next: CallNext) -> Response:
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/assets/"):
            response.headers.update(NO_STORE_HEADERS)
        return response

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/favicon.ico", include_in_schema=False)
    async def favicon() -> FileResponse:
        return FileResponse(STATIC_DIR / "favicon.svg", media_type="image/svg+xml")

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "service": "frontend", "category": "Frontend Service"}

    @app.get("/ready")
    async def ready() -> dict[str, Any]:
        upstream = await gateway.request("GET", "/ready")
        return {"status": "ready", "service": "frontend", "gateway": upstream.json()}

    @app.api_route(
        "/api/{path:path}",
        methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        include_in_schema=False,
    )
    async def api_proxy(path: str, request: Request) -> Response:
        headers = {name: value for name, value in request.headers.items() if name.lower() in PROXY_HEADERS}
        upstream = await gateway.request(
            request.method,
            f"/{path}",
            params=list(request.query_params.multi_items()),
            content=await request.body(),
            headers=headers,
        )
        return _relay(upstream)

    return app
