from __future__ import annotations

from pydantic import Field, SecretStr

from chatengine.common.settings import ServiceSettings


class RetrievalSettings(ServiceSettings):
    # `memory://` keeps chunks in process memory, for tests and quick local runs.
    vector_database_url: SecretStr = Field(SecretStr(""), alias="CHATENGINE_VECTOR_DATABASE_URL")
    top_k: int = Field(8, alias="TOP_K", ge=1, le=50)
    match_simple_plurals: bool = Field(False, alias="MATCH_SIMPLE_PLURALS")
