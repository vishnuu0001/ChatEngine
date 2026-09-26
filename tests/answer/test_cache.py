from __future__ import annotations

from pathlib import Path

from chatengine.answer.cache import ResponseCache, cache_key


def test_writing_for_a_new_snapshot_drops_older_answers(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path / "cache.sqlite3")
    cache.put("old-answer", "snap-1", b"old")
    cache.put("new-answer", "snap-2", b"new")

    assert cache.get("old-answer") is None
    assert cache.get("new-answer") == b"new"


def test_cache_key_normalises_whitespace_and_tracks_config() -> None:
    base = cache_key("What is  the SLA?", "snap", "digest", {"top_k": 8}, {"threshold": 0.6})
    assert base == cache_key("What is the SLA?", "snap", "digest", {"top_k": 8}, {"threshold": 0.6})
    assert base != cache_key("What is the SLA?", "snap", "digest", {"top_k": 9}, {"threshold": 0.6})
    assert base != cache_key("What is the SLA?", "snap", "other-digest", {"top_k": 8}, {"threshold": 0.6})
