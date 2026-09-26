from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

import httpx
from fastapi import HTTPException, Request

APP_PERMISSION = "CHATENGINE"
ADMIN_ROLE = "admin"
SESSION_CHECK_TIMEOUT_SECONDS = 5.0


def portal_session_guard(
    required: bool, session_url: str, http: httpx.AsyncClient
) -> Callable[[Request], Awaitable[None]]:
    """Build a dependency that checks the signed portal token against its live session."""

    async def require_portal_session(request: Request) -> None:
        if not required:
            return
        authorization = request.headers.get("Authorization", "")
        if not authorization.lower().startswith("bearer "):
            raise HTTPException(status_code=401, detail="Portal authentication is required.")
        try:
            response = await http.get(
                session_url,
                headers={"Authorization": authorization},
                timeout=SESSION_CHECK_TIMEOUT_SECONDS,
            )
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=503, detail="Portal session validation is temporarily unavailable."
            ) from exc
        if response.status_code != 200:
            status = 401 if response.status_code == 401 else 403
            raise HTTPException(status_code=status, detail="Portal session is invalid or expired.")
        _require_chatengine_access(response.json())

    return require_portal_session


def _require_chatengine_access(session: Any) -> None:
    user = session.get("user") if isinstance(session, dict) else None
    if not isinstance(user, dict):
        raise HTTPException(status_code=403, detail="Portal session is invalid or expired.")
    if user.get("role") != ADMIN_ROLE and APP_PERMISSION not in user.get("apps", []):
        raise HTTPException(status_code=403, detail="Your account does not have ChatEngine access.")
