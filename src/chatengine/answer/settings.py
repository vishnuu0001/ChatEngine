from __future__ import annotations

from pathlib import Path

from pydantic import Field, field_validator

from chatengine.common.settings import DATA_DIR, ServiceSettings


class AnswerSettings(ServiceSettings):
    ollama_host: str = Field("http://localhost:11434", alias="OLLAMA_HOST")
    ollama_model: str = Field("qwen3.5:9b", alias="OLLAMA_MODEL")
    ollama_timeout_seconds: float = Field(120.0, alias="OLLAMA_TIMEOUT_SECONDS", gt=0)
    model_lock_path: Path = Field(Path("model.lock"), alias="CHATENGINE_MODEL_LOCK")
    cache_path: Path = Field(DATA_DIR / "answer_cache.sqlite3", alias="CHATENGINE_CACHE_PATH")
    cache_enabled: bool = Field(True, alias="CACHE_ENABLED")
    grounding_threshold: float = Field(0.60, alias="GROUNDING_THRESHOLD", ge=0.0, le=1.0)

    @field_validator("ollama_host")
    @classmethod
    def _strip_trailing_slash(cls, value: str) -> str:
        return value.rstrip("/")
