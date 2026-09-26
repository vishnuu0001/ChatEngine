from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from chatengine.answer.ollama import InvalidModelOutputError, ModelLockError, OllamaClient
from chatengine.common.models import Passage, RetrievalMatch


def ollama(tmp_path: Path, handler: Any) -> OllamaClient:
    return OllamaClient(
        "http://ollama.test", "qwen3.5:9b", tmp_path / "model.lock", transport=httpx.MockTransport(handler)
    )


def chat_reply(content: Any) -> httpx.Response:
    return httpx.Response(
        200, json={"message": {"content": content if isinstance(content, str) else json.dumps(content)}}
    )


@pytest.mark.anyio
async def test_chat_disables_thinking_and_requests_json_schema(tmp_path: Path) -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        return chat_reply({"found": False, "sentences": [], "not_covered": ""})

    result = await ollama(tmp_path, handler).answer([], "What is missing?")

    assert result == {"found": False, "sentences": [], "not_covered": ""}
    assert captured["stream"] is False
    assert captured["think"] is False
    assert captured["options"]["temperature"] == 0
    assert captured["format"]["required"] == ["found", "sentences", "not_covered"]
    prompts = "\n".join(message["content"] for message in captured["messages"])
    assert "provide one minimal example" in prompts
    assert "Exclude adjacent examples" in prompts


@pytest.mark.anyio
async def test_unique_attachment_alias_is_canonicalised_before_verification(tmp_path: Path) -> None:
    passage = Passage(
        passage_id="attachment-att786435:1:1",
        snapshot_id="snapshot",
        page_id="attachment-att786435",
        page_title="Python slides",
        page_version=1,
        page_url="https://example.test/pdf",
        ancestor_path="Root",
        heading_path="",
        ordinal=1,
        text="When a function has default values, you can use keyword arguments to give a few values.",
        sha256="hash",
    )
    match = RetrievalMatch(passage, 1, 10, ["keyword"], {"keyword": 1}, {"keyword": [(49, 56)]})
    reply = {
        "found": True,
        "sentences": [
            {
                "text": "You can use keyword arguments when a function has default values.",
                "passage_ids": ["attachment-att786435"],
                "evidence_quote": "When a function has default values",
            }
        ],
        "not_covered": "",
    }

    payload = await ollama(tmp_path, lambda request: chat_reply(reply)).answer([match], "When?")

    assert payload["sentences"][0]["passage_ids"] == ["attachment-att786435:1:1"]


@pytest.mark.anyio
@pytest.mark.parametrize("content", ["not json", "[1, 2]"])
async def test_non_object_output_is_invalid(tmp_path: Path, content: str) -> None:
    with pytest.raises(InvalidModelOutputError):
        await ollama(tmp_path, lambda request: chat_reply(content)).answer([], "Q?")


@pytest.mark.anyio
async def test_model_lock_is_written_then_enforced(tmp_path: Path) -> None:
    digest = {"value": "digest-1"}

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"models": [{"name": "qwen3.5:9b", "digest": digest["value"]}]})

    client = ollama(tmp_path, handler)
    assert (await client.model_identity()).digest == "digest-1"
    assert json.loads((tmp_path / "model.lock").read_text()) == {"digest": "digest-1", "model": "qwen3.5:9b"}

    digest["value"] = "digest-2"
    with pytest.raises(ModelLockError):
        await client.model_identity()
    assert (await client.model_identity(allow_model_change=True)).digest == "digest-2"
