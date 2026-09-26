"""Byte-exact response cache. A hit returns the stored bytes unchanged."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from chatengine.answer.ollama import SYSTEM_PROMPT
from chatengine.common.text import canonical_json, normalise_question, sha256_hex

SCHEMA = """
CREATE TABLE IF NOT EXISTS response_cache (
  cache_key TEXT PRIMARY KEY,
  snapshot_id TEXT NOT NULL,
  response BLOB NOT NULL,
  created_at TEXT NOT NULL
);
"""


def cache_key(
    question: str,
    snapshot_id: str,
    model_digest: str,
    retrieval_config: dict[str, Any],
    verification_config: dict[str, Any],
) -> str:
    parts = {
        "question": normalise_question(question),
        "snapshot_id": snapshot_id,
        "model_digest": model_digest,
        "retrieval_config_hash": sha256_hex(canonical_json(retrieval_config)),
        "system_prompt_hash": sha256_hex(SYSTEM_PROMPT),
        "verification_config_hash": sha256_hex(canonical_json(verification_config)),
    }
    return sha256_hex(canonical_json(parts))


class ResponseCache:
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as con:
            con.executescript(SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        con = sqlite3.connect(self.path)
        try:
            yield con
            con.commit()
        finally:
            con.close()

    def get(self, key: str) -> bytes | None:
        with self._connect() as con:
            row = con.execute("SELECT response FROM response_cache WHERE cache_key=?", (key,)).fetchone()
        return bytes(row[0]) if row else None

    def put(self, key: str, snapshot_id: str, response: bytes) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as con:
            # Retrieval keeps a single live snapshot, so answers for any other snapshot can
            # never be requested again. Dropping them here keeps the cache bounded without a
            # separate invalidation call from ingestion.
            con.execute("DELETE FROM response_cache WHERE snapshot_id<>?", (snapshot_id,))
            con.execute(
                "INSERT OR REPLACE INTO response_cache VALUES (?,?,?,?)", (key, snapshot_id, response, now)
            )
