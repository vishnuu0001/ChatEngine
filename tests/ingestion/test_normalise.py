from __future__ import annotations

from pathlib import Path

import pytest

from chatengine.ingestion.normalise import split_passages, storage_to_text

GOLDEN = Path(__file__).parent / "golden"


@pytest.mark.parametrize("name", ["headings", "table", "code"])
def test_normaliser_golden(name: str) -> None:
    actual = storage_to_text((GOLDEN / f"{name}.xhtml").read_text(encoding="utf-8"))
    assert actual == (GOLDEN / f"{name}.txt").read_text(encoding="utf-8").strip()


def test_passages_have_stable_ordinals_and_heading_paths() -> None:
    text = "## One\n\nFirst sentence. Second sentence.\n\n## Two\n\nFinal sentence."
    values = split_passages(text, 40)
    assert [(v.ordinal, v.heading_path) for v in values] == [(0, "One"), (1, "Two")]
    assert all(len(value.text) <= 40 for value in values)


def test_parent_heading_is_retained_when_child_heading_precedes_content() -> None:
    text = storage_to_text(
        "<h2>Core processing flows</h2>"
        "<h3>Login and portal SSO</h3>"
        "<p>User signs in locally or arrives with a signed portal token.</p>"
    )

    assert text.startswith("## Core processing flows\n\n### Login and portal SSO")
    passages = split_passages(text)
    assert len(passages) == 1
    assert passages[0].heading_path == "Core processing flows / Login and portal SSO"
    assert passages[0].text == "User signs in locally or arrives with a signed portal token."


def test_oversized_sentence_is_kept_whole() -> None:
    sentence = "word " * 60 + "end."
    passages = split_passages(sentence.strip(), 100)
    assert [p.text for p in passages] == [sentence.strip()]
