from __future__ import annotations

from pydantic import Field

from chatengine.common.settings import ServiceSettings


class FrontendSettings(ServiceSettings):
    """Frontend configuration inherited from the shared service contract."""

    api_timeout_seconds: float = Field(900.0, alias="FRONTEND_API_TIMEOUT_SECONDS", gt=0)
