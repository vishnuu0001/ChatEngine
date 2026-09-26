"""In-process stand-ins for the retrieval service and Ollama."""

from __future__ import annotations

from typing import Any

from chatengine.answer.ollama import ModelIdentity
from chatengine.common.models import RetrievalMatch, SearchResult


class FakeRetriever:
    def __init__(self, result: SearchResult) -> None:
        self.result = result

    async def search(self, question: str, snapshot_id: str | None) -> SearchResult:
        return self.result


class FakeGenerator:
    def __init__(self, responses: list[dict[str, Any] | Exception]) -> None:
        self.responses = responses
        self.calls = 0

    async def model_identity(self, *, allow_model_change: bool = False) -> ModelIdentity:
        return ModelIdentity("fake:1", "digest-1")

    async def answer(
        self, matches: list[RetrievalMatch], question: str, failure_block: str = ""
    ) -> dict[str, Any]:
        value = self.responses[min(self.calls, len(self.responses) - 1)]
        self.calls += 1
        if isinstance(value, Exception):
            raise value
        return value
