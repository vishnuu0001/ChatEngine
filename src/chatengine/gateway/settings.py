from __future__ import annotations

from pydantic import Field

from chatengine.common.settings import ServiceSettings


class GatewaySettings(ServiceSettings):
    auth_required: bool = Field(True, alias="CHATENGINE_AUTH_REQUIRED")
    portal_session_url: str = Field(
        "http://127.0.0.1:5001/api/auth/session", alias="CHATENGINE_PORTAL_SESSION_URL"
    )
    sync_timeout_seconds: float = Field(900.0, alias="GATEWAY_SYNC_TIMEOUT_SECONDS", gt=0)
    ask_timeout_seconds: float = Field(600.0, alias="GATEWAY_ASK_TIMEOUT_SECONDS", gt=0)
