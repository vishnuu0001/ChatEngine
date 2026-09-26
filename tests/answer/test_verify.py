from __future__ import annotations

from dataclasses import replace
from typing import Any

from chatengine.answer.verify import verify_payload
from chatengine.common.models import Passage, RetrievalMatch

STOPWORDS = frozenset({"the", "is", "for", "this"})
SOURCE = "The SLA response target is 45 minutes for Priority 1 incidents."


def match(text: str = SOURCE) -> RetrievalMatch:
    passage = Passage(
        "10:2:0", "snap", "10", "SLA policy", 2, "https://example.test/10", "Root", "Targets", 0, text, "hash"
    )
    return RetrievalMatch(passage, 1, 16, ["SLA"], {"SLA": 1}, {"SLA": [(4, 7)]})


def payload(
    text: str, pid: str = "10:2:0", quote: str = "The SLA response target is 45 minutes"
) -> dict[str, Any]:
    return {
        "found": True,
        "sentences": [{"text": text, "passage_ids": [pid], "evidence_quote": quote}],
        "not_covered": "",
    }


def test_fabricated_number_removed() -> None:
    checks, _ = verify_payload(payload("The SLA response target is 46 minutes."), [match()], STOPWORDS)
    assert not checks[0].passed and "46" in checks[0].reason


def test_wrong_passage_id_rejected() -> None:
    checks, _ = verify_payload(
        payload("The SLA response target is 45 minutes.", pid="wrong"), [match()], frozenset()
    )
    assert not checks[0].passed and "unknown" in checks[0].reason


def test_invented_quote_rejected() -> None:
    value = payload("The SLA response target is 45 minutes.", quote="Invented evidence quotation")
    checks, _ = verify_payload(value, [match()], frozenset())
    assert not checks[0].passed and "exact" in checks[0].reason


def test_valid_sentence_accepted() -> None:
    checks, _ = verify_payload(payload("The SLA response target is 45 minutes."), [match()], STOPWORDS)
    assert checks[0].passed


def test_pdf_line_wrapping_does_not_invalidate_exact_words() -> None:
    wrapped = match("The SLA response\ntarget is 45 minutes for Priority 1 incidents.")
    checks, _ = verify_payload(payload("The SLA response target is 45 minutes."), [wrapped], STOPWORDS)
    assert checks[0].passed


def test_model_literal_newline_escape_matches_pdf_line_break() -> None:
    wrapped = match("The SLA response\ntarget is 45 minutes for Priority 1 incidents.")
    value = payload("The SLA response target is 45 minutes.", quote="The SLA response\\ntarget is 45 minutes")
    checks, _ = verify_payload(value, [wrapped], STOPWORDS)
    assert checks[0].passed


def test_multiple_sentences_in_one_item_are_rejected() -> None:
    value = payload("The SLA response target is 45 minutes. Priority 1 incidents use this target.")
    checks, _ = verify_payload(value, [match()], STOPWORDS)
    assert not checks[0].passed and "multiple" in checks[0].reason


def test_schema_violation_is_reported_once() -> None:
    checks, not_covered = verify_payload({"found": True}, [match()], STOPWORDS)
    assert [(c.index, c.passed, c.sentence) for c in checks] == [(0, False, None)]
    assert not_covered == ""


def test_low_grounding_is_rejected() -> None:
    source = replace(match().passage, text="The SLA response target is 45 minutes.")
    value = payload("The SLA response target is 45 minutes according to regional escalation managers.")
    checks, _ = verify_payload(value, [RetrievalMatch(source, 1, 1, [], {}, {})], STOPWORDS)
    assert not checks[0].passed and "grounding" in checks[0].reason
