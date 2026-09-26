"""HTTP plumbing shared by the services: request ids, the internal token and upstream errors."""

from __future__ import annotations

import re
import secrets
import uuid
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from typing import Any

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse

REQUEST_ID_HEADER = "X-Request-ID"
INTERNAL_TOKEN_HEADER = "X-Internal-Token"
# Probes stay reachable without the token so orchestrators can check liveness.
OPEN_PATHS = frozenset({"/health", "/ready"})
_REQUEST_ID_RE = re.compile(r"[A-Za-z0-9._-]{1,64}")

request_id_var: ContextVar[str] = ContextVar("request_id", default="-")

CallNext = Callable[[Request], Awaitable[Response]]


class UpstreamError(Exception):
    """A call to another ChatEngine service failed. The status is relayed to our caller."""

    def __init__(self, service: str, status_code: int, detail: str) -> None:
        super().__init__(f"{service}: {detail}")
        self.service = service
        self.status_code = status_code
        self.detail = detail

    @classmethod
    def from_response(cls, service: str, response: httpx.Response) -> UpstreamError:
        detail = None
        try:
            body = response.json()
        except ValueError:
            body = None
        if isinstance(body, dict) and isinstance(body.get("detail"), str):
            detail = body["detail"]
        return cls(
            service,
            response.status_code,
            detail or f"The {service} service returned HTTP {response.status_code}.",
        )

    @classmethod
    def unavailable(cls, service: str) -> UpstreamError:
        return cls(service, 503, f"The {service} service is unavailable.")


def outbound_headers(internal_token: str) -> dict[str, str]:
    headers = {}
    request_id = request_id_var.get()
    if request_id != "-":
        headers[REQUEST_ID_HEADER] = request_id
    if internal_token:
        headers[INTERNAL_TOKEN_HEADER] = internal_token
    return headers


class ServiceClient:
    """Blocking client for another ChatEngine service."""

    def __init__(
        self,
        service: str,
        base_url: str,
        internal_token: str = "",
        *,
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.service = service
        self._token = internal_token
        self._http = httpx.Client(
            base_url=base_url, timeout=httpx.Timeout(timeout, connect=5.0), transport=transport
        )

    def request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        headers = {**outbound_headers(self._token), **kwargs.pop("headers", {})}
        try:
            response = self._http.request(method, path, headers=headers, **kwargs)
        except httpx.HTTPError as exc:
            raise UpstreamError.unavailable(self.service) from exc
        if response.is_error:
            raise UpstreamError.from_response(self.service, response)
        return response

    def close(self) -> None:
        self._http.close()


class AsyncServiceClient:
    """Async client for another ChatEngine service."""

    def __init__(
        self,
        service: str,
        base_url: str,
        internal_token: str = "",
        *,
        timeout: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.service = service
        self._token = internal_token
        self._http = httpx.AsyncClient(
            base_url=base_url, timeout=httpx.Timeout(timeout, connect=5.0), transport=transport
        )

    async def request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        headers = {**outbound_headers(self._token), **kwargs.pop("headers", {})}
        try:
            response = await self._http.request(method, path, headers=headers, **kwargs)
        except httpx.HTTPError as exc:
            raise UpstreamError.unavailable(self.service) from exc
        if response.is_error:
            raise UpstreamError.from_response(self.service, response)
        return response

    async def aclose(self) -> None:
        await self._http.aclose()


def install_request_ids(app: FastAPI) -> None:
    @app.middleware("http")
    async def assign_request_id(request: Request, call_next: CallNext) -> Response:
        incoming = request.headers.get(REQUEST_ID_HEADER, "")
        request_id = incoming if _REQUEST_ID_RE.fullmatch(incoming) else uuid.uuid4().hex
        token = request_id_var.set(request_id)
        try:
            response = await call_next(request)
        finally:
            request_id_var.reset(token)
        response.headers[REQUEST_ID_HEADER] = request_id
        return response


def install_internal_token(app: FastAPI, token: str) -> None:
    if not token:
        return
    expected = token.encode("utf-8")

    @app.middleware("http")
    async def check_internal_token(request: Request, call_next: CallNext) -> Response:
        supplied = request.headers.get(INTERNAL_TOKEN_HEADER, "").encode("utf-8")
        if request.url.path not in OPEN_PATHS and not secrets.compare_digest(supplied, expected):
            return JSONResponse({"detail": "Internal service token is missing or invalid."}, status_code=401)
        return await call_next(request)


def install_error_mapping(app: FastAPI, statuses: dict[type[Exception], int]) -> None:
    """Report domain exceptions as `{"detail": message}` with the given status codes."""

    async def upstream(_request: Request, exc: Exception) -> JSONResponse:
        assert isinstance(exc, UpstreamError)
        return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)

    app.add_exception_handler(UpstreamError, upstream)
    for error_type, status_code in statuses.items():
        app.add_exception_handler(error_type, _detail_handler(status_code))


def _detail_handler(status_code: int) -> Callable[[Request, Exception], Awaitable[JSONResponse]]:
    async def handle(_request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=status_code)

    return handle


def install_internal_service(app: FastAPI, internal_token: str, statuses: dict[type[Exception], int]) -> None:
    # Starlette runs the most recently added middleware first, so the request id is
    # assigned before the token check can reject anything.
    install_internal_token(app, internal_token)
    install_request_ids(app)
    install_error_mapping(app, statuses)
