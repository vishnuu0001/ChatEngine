from __future__ import annotations

import json
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from chatengine.answer.app import create_app
from chatengine.answer.ollama import OllamaClient
from chatengine.answer.settings import AnswerSettings
from chatengine.common.framework import NOT_FOUND
from chatengine.common.models import SearchResult
from tests.answer.fakes import FakeRetriever
from tests.factories import make_match, make_passage, search_result

SLA_TEXT = "The SLA target is 45 minutes."


def ollama_handler(request: httpx.Request) -> httpx.Response:
    if request.url.path == "/api/tags":
        return httpx.Response(200, json={"models": [{"name": "qwen3.5:9b", "digest": "digest-1"}]})
    reply = {
        "found": True,
        "sentences": [{"text": SLA_TEXT, "passage_ids": ["10:1:0"], "evidence_quote": SLA_TEXT}],
        "not_covered": "",
    }
    return httpx.Response(200, json={"message": {"content": json.dumps(reply)}})


def client(tmp_path: Path, result: SearchResult) -> TestClient:
    settings = AnswerSettings(
        CHATENGINE_MODEL_LOCK=tmp_path / "model.lock", CHATENGINE_CACHE_PATH=tmp_path / "cache.sqlite3"
    )
    ollama = OllamaClient(
        "http://ollama.test",
        "qwen3.5:9b",
        settings.model_lock_path,
        transport=httpx.MockTransport(ollama_handler),
    )
    return TestClient(create_app(settings, ollama=ollama, retriever=FakeRetriever(result)))


def test_answer_is_returned_as_json(tmp_path: Path) -> None:
    result = search_result([make_match(make_passage("10:1:0", "SLA", SLA_TEXT))])

    response = client(tmp_path, result).post("/ask", json={"question": "What is the SLA target?"})

    assert response.headers["content-type"] == "application/json"
    assert response.json()["answer"] == SLA_TEXT


def test_not_found_is_plain_text(tmp_path: Path) -> None:
    response = client(tmp_path, search_result([])).post("/ask", json={"question": "unicorn habitat"})

    assert response.headers["content-type"].startswith("text/plain")
    assert response.text == NOT_FOUND


def test_changed_model_digest_is_a_conflict(tmp_path: Path) -> None:
    (tmp_path / "model.lock").write_text('{"digest":"older","model":"qwen3.5:9b"}\n', encoding="utf-8")
    result = search_result([make_match(make_passage("10:1:0", "SLA", SLA_TEXT))])

    response = client(tmp_path, result).post("/ask", json={"question": "What is the SLA target?"})

    assert response.status_code == 409
    assert "model.lock" in response.json()["detail"]
