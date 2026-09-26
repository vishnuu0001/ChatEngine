from __future__ import annotations

from pathlib import Path

from pydantic import Field, SecretStr, field_validator

from chatengine.common.settings import DATA_DIR, ServiceSettings


class MissingConfluenceSettingsError(RuntimeError):
    def __init__(self, names: list[str]) -> None:
        super().__init__(f"{', '.join(names)} must be set before syncing.")
        self.names = names


class IngestionSettings(ServiceSettings):
    confluence_base_url: str = Field("", alias="CONFLUENCE_BASE_URL")
    confluence_email: str = Field("", alias="CONFLUENCE_EMAIL")
    confluence_api_token: SecretStr = Field(SecretStr(""), alias="CONFLUENCE_API_TOKEN")
    confluence_root_folder_id: str = Field("", alias="CONFLUENCE_ROOT_FOLDER_ID")
    confluence_space_key: str = Field("", alias="CONFLUENCE_SPACE_KEY")
    database_path: Path = Field(DATA_DIR / "confluence_rag.sqlite3", alias="CHATENGINE_DATABASE_PATH")
    max_passage_chars: int = Field(1200, alias="MAX_PASSAGE_CHARS", ge=100, le=5000)
    max_attachment_bytes: int = Field(25 * 1024 * 1024, alias="MAX_ATTACHMENT_BYTES", ge=1024)
    request_timeout_seconds: float = Field(30.0, alias="REQUEST_TIMEOUT_SECONDS", gt=0)
    max_retries: int = Field(5, alias="MAX_RETRIES", ge=0, le=10)
    sync_reuse_seconds: float = Field(30.0, alias="SYNC_REUSE_SECONDS", ge=0)

    @field_validator("confluence_base_url")
    @classmethod
    def _strip_trailing_slash(cls, value: str) -> str:
        return value.rstrip("/")

    def missing_confluence_settings(self) -> list[str]:
        required = {
            "CONFLUENCE_BASE_URL": self.confluence_base_url,
            "CONFLUENCE_EMAIL": self.confluence_email,
            "CONFLUENCE_API_TOKEN": self.confluence_api_token.get_secret_value(),
            "CONFLUENCE_ROOT_FOLDER_ID": self.confluence_root_folder_id,
        }
        return [name for name, value in required.items() if not value]
