from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from chatengine.answer.cache import ResponseCache
from chatengine.answer.ollama import InvalidModelOutputError
from chatengine.answer.pipeline import EMPTY_QUERY_BYTES, NOT_FOUND_BYTES, AnswerPipeline
from chatengine.common.framework import FRAMEWORK_NAME, PIPELINE_STAGES
from chatengine.common.models import SearchResult
from chatengine.common.text import load_stopwords
from tests.answer.fakes import FakeGenerator, FakeRetriever
from tests.factories import make_match, make_passage, search_result

pytestmark = pytest.mark.anyio

SLA_TEXT = "The SLA target is 45 minutes."


def sentence(text: str, quote: str | None = None) -> dict[str, Any]:
    return {"text": text, "passage_ids": ["10:1:0"], "evidence_quote": quote or text}


def answer(*sentences: dict[str, Any]) -> dict[str, Any]:
    return {"found": True, "sentences": list(sentences), "not_covered": ""}


def pipeline(
    generator: FakeGenerator, text: str = SLA_TEXT, cache: ResponseCache | None = None
) -> AnswerPipeline:
    result = search_result([make_match(make_passage("10:1:0", "SLA", text))])
    return AnswerPipeline(
        FakeRetriever(result), generator, load_stopwords(), grounding_threshold=0.60, cache=cache
    )


async def test_retry_fixes_invalid_generation() -> None:
    bad = answer(sentence("The SLA target is 99 minutes.", SLA_TEXT))
    generator = FakeGenerator([bad, answer(sentence(SLA_TEXT))])

    result = json.loads(await pipeline(generator).ask("What is the SLA target?"))

    assert result["metadata"]["retry_used"] is True
    assert result["answer"] == SLA_TEXT
    assert result["answer_blocks"] == [{"format": "paragraph", "text": SLA_TEXT}]
    assert generator.calls == 2


async def test_retry_retains_all_verified_details_without_internal_warning() -> None:
    text = "The API starts to strain under heavy aggregation. Every filter becomes an API call."
    strain = "The API starts to strain under heavy aggregation."
    first = answer(sentence("Live-OData starts to strain.", strain), sentence(strain))
    retry = answer(sentence("Every filter becomes an API call."))

    result = json.loads(await pipeline(FakeGenerator([first, retry]), text).ask("When does the API strain?"))

    assert result["answer"].splitlines() == [strain, "Every filter becomes an API call."]
    assert result["not_covered"] == ""
    assert len(result["answer_blocks"]) == len({item["text"] for item in result["answer_blocks"]})
    assert any(item["status"].startswith("removed:") for item in result["metadata"]["verification"])


async def test_invalid_json_gets_one_correction_attempt() -> None:
    generator = FakeGenerator([InvalidModelOutputError("invalid JSON"), answer(sentence(SLA_TEXT))])

    result = json.loads(await pipeline(generator).ask("What is the SLA target?"))

    assert result["answer"] == SLA_TEXT
    assert result["metadata"]["retry_used"] is True
    assert generator.calls == 2


async def test_invalid_json_twice_returns_exact_not_found() -> None:
    generator = FakeGenerator([InvalidModelOutputError("invalid"), InvalidModelOutputError("still invalid")])
    assert await pipeline(generator).ask("What is the SLA target?") == NOT_FOUND_BYTES
    assert generator.calls == 2


async def test_no_matches_never_calls_the_model() -> None:
    generator = FakeGenerator([answer(sentence(SLA_TEXT))])
    empty = AnswerPipeline(
        FakeRetriever(search_result([])), generator, load_stopwords(), grounding_threshold=0.60
    )
    assert await empty.ask("Where is the unicorn habitat?") == NOT_FOUND_BYTES
    assert generator.calls == 0


async def test_empty_query_short_circuits() -> None:
    generator = FakeGenerator([answer(sentence(SLA_TEXT))])
    empty = AnswerPipeline(
        FakeRetriever(SearchResult(empty_query=True)), generator, load_stopwords(), grounding_threshold=0.60
    )
    assert await empty.ask("what is the") == EMPTY_QUERY_BYTES
    assert generator.calls == 0


async def test_byte_identical_with_cache(tmp_path: Path) -> None:
    generator = FakeGenerator([answer(sentence(SLA_TEXT))])
    service = pipeline(generator, cache=ResponseCache(tmp_path / "cache.sqlite3"))

    first = await service.ask("What is the SLA target?")
    second = await service.ask("What   is the SLA target?")

    assert first == second
    assert generator.calls == 1


async def test_byte_identical_without_cache() -> None:
    generator = FakeGenerator([answer(sentence(SLA_TEXT))])
    service = pipeline(generator)
    assert await service.ask("What is the SLA target?") == await service.ask("What is the SLA target?")
    assert generator.calls == 2


async def test_response_metadata_describes_the_framework() -> None:
    result = json.loads(
        await pipeline(FakeGenerator([answer(sentence(SLA_TEXT))])).ask("What is the SLA target?")
    )

    metadata = result["metadata"]
    assert metadata["rag_framework"] == FRAMEWORK_NAME
    assert metadata["pipeline_stages"] == list(PIPELINE_STAGES)
    assert metadata["vector_similarity_used"] is False
    assert metadata["K"] == 8
    assert result["sources"][0]["passage_id"] == "10:1:0"


async def test_internal_verification_commentary_is_not_exposed_as_a_source_limitation() -> None:
    response = answer(sentence(SLA_TEXT))
    response["not_covered"] = (
        "The Decimal example was omitted because verification failures caused its "
        "content-word grounding score to fall below the 0.600 threshold."
    )

    result = json.loads(await pipeline(FakeGenerator([response])).ask("What is the SLA target?"))

    assert result["answer"] == SLA_TEXT
    assert result["not_covered"] == ""


async def test_specific_user_facing_coverage_gap_is_preserved() -> None:
    response = answer(sentence(SLA_TEXT))
    response["not_covered"] = "The Confluence content does not specify the escalation owner."

    result = json.loads(await pipeline(FakeGenerator([response])).ask("What is the SLA and owner?"))

    assert result["not_covered"] == "The Confluence content does not specify the escalation owner."
