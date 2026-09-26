from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# Runtime files live below the working directory; the launchers and containers set it.
DATA_DIR = Path("data")


class ServiceSettings(BaseSettings):
    """Settings every service understands. Values come from the process environment only."""

    model_config = SettingsConfigDict(env_file=None, extra="ignore", case_sensitive=True)

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field("INFO", alias="LOG_LEVEL")
    internal_token: SecretStr = Field(SecretStr(""), alias="CHATENGINE_INTERNAL_TOKEN")
    stopwords_path: Path | None = Field(None, alias="CHATENGINE_STOPWORDS_PATH")
    ingestion_url: str = Field("http://127.0.0.1:8101", alias="CHATENGINE_INGESTION_URL")
    retrieval_url: str = Field("http://127.0.0.1:8102", alias="CHATENGINE_RETRIEVAL_URL")
    answer_url: str = Field("http://127.0.0.1:8103", alias="CHATENGINE_ANSWER_URL")
    gateway_url: str = Field("http://127.0.0.1:8100", alias="CHATENGINE_GATEWAY_URL")
