from __future__ import annotations

from pydantic import TypeAdapter

from chatengine.common.http import AsyncServiceClient
from chatengine.common.models import SearchResult

_SEARCH_RESULT = TypeAdapter(SearchResult)


class RetrievalClient:
    def __init__(self, client: AsyncServiceClient) -> None:
        self._client = client

    async def search(self, question: str, snapshot_id: str | None) -> SearchResult:
        response = await self._client.request(
            "POST", "/search", json={"question": question, "snapshot_id": snapshot_id}
        )
        return _SEARCH_RESULT.validate_python(response.json())

    async def aclose(self) -> None:
        await self._client.aclose()
