from __future__ import annotations

import pytest

from chatengine.retrieval.errors import QueryRejectedError
from chatengine.retrieval.query import QueryTerms, extract_query_terms
from chatengine.retrieval.ranking import rank_candidates
from tests.factories import make_passage


@pytest.mark.parametrize(("text", "count"), [("port", 1), ("Port,", 1), ("report portal import", 0)])
def test_whole_word_port(text: str, count: int) -> None:
    matches, _ = rank_candidates([make_passage("1:1:0", "A", text)], QueryTerms(("port",)), top_k=8)
    assert len(matches) == count


@pytest.mark.parametrize(
    ("term", "text"),
    [("v2.1", "Use v2.1, today."), ("SAP-HANA", "SAP-HANA is present."), ("api/v1", "Call api/v1 now.")],
)
def test_compound_tokens_match_exactly(term: str, text: str) -> None:
    matches, _ = rank_candidates([make_passage("1:1:0", "A", text)], QueryTerms((term,)))
    assert matches


def test_plural_flag() -> None:
    passage = make_passage("1:1:0", "A", "ports")
    assert not rank_candidates([passage], QueryTerms(("port",)), simple_plurals=False)[0]
    assert rank_candidates([passage], QueryTerms(("port",)), simple_plurals=True)[0]


def test_query_extraction_quotes_acronyms_and_sorting() -> None:
    result = extract_query_terms(
        'What is "service level" for SLA in api/v1?', frozenset({"what", "is", "for", "in"})
    )
    assert result.words == ("api/v1", "service level", "SLA")


def test_advanced_prefix_is_passed_through() -> None:
    result = extract_query_terms("re:^SLA.*45$", frozenset())
    assert result == QueryTerms(words=(), advanced_pattern="^SLA.*45$")


def test_instruction_word_query_matches_hierarchical_confluence_heading() -> None:
    terms = extract_query_terms("Explain Core processing flows?", frozenset({"explain"}))
    source = make_passage(
        "589825:1:0",
        "Novastra_ITSM_Low_Level_Design",
        "User signs in locally or arrives with a signed portal token.",
        heading_path="Core processing flows / Login and portal SSO",
    )

    matches, _ = rank_candidates([source], terms)

    assert terms.words == ("Core", "flows", "processing")
    assert len(matches) == 1
    assert matches[0].matched_words == ["Core", "flows", "processing"]


def test_tier_one_always_precedes_partial_and_order_is_stable() -> None:
    pages = [
        make_passage("2:1:0", "Zulu", "alpha beta gamma"),
        make_passage("1:1:0", "Alpha", "alpha beta"),
        make_passage("3:1:0", "Beta", "alpha beta"),
    ]
    terms = QueryTerms(("alpha", "beta", "gamma"))
    orders = set()
    for _ in range(50):
        results, _ = rank_candidates(list(reversed(pages)), terms)
        assert results[0].tier == 1
        orders.add(tuple(m.passage.passage_id for m in results))
    assert orders == {("2:1:0",)}


def test_partial_matches_are_used_when_no_exact_match_exists() -> None:
    pages = [make_passage("1:1:0", "One", "alpha beta"), make_passage("2:1:0", "Two", "alpha gamma")]

    results, _ = rank_candidates(pages, QueryTerms(("alpha", "beta", "gamma")))

    assert [result.passage.passage_id for result in results] == ["1:1:0", "2:1:0"]
    assert all(result.tier == 2 for result in results)


def test_advanced_redos_times_out_safely() -> None:
    huge = "a" * 100_000 + "!"
    with pytest.raises(QueryRejectedError, match="timed out"):
        rank_candidates([make_passage("1:1:0", "A", huge)], QueryTerms((), r"(a+)+$"))
