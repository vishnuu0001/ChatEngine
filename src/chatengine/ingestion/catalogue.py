"""SQLite catalogue of crawl runs, page bodies and passages. Owned by the ingestion service."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from chatengine.common.models import Passage
from chatengine.common.text import canonical_json, sha256_hex
from chatengine.ingestion.models import PageDocument
from chatengine.ingestion.normalise import NORMALISER_VERSION, split_passages

SCHEMA = """
PRAGMA foreign_keys=ON;
CREATE TABLE IF NOT EXISTS crawl_runs (
  snapshot_id TEXT PRIMARY KEY,
  started_at TEXT NOT NULL,
  completed_at TEXT NOT NULL,
  root_folder_id TEXT NOT NULL,
  page_count INTEGER NOT NULL,
  crawl_log_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS pages (
  snapshot_id TEXT NOT NULL,
  page_id TEXT NOT NULL,
  title TEXT NOT NULL,
  version INTEGER NOT NULL,
  last_modified TEXT NOT NULL,
  parent_id TEXT,
  ancestor_path TEXT NOT NULL,
  web_url TEXT NOT NULL,
  storage_body TEXT NOT NULL,
  text TEXT NOT NULL,
  text_sha256 TEXT NOT NULL,
  normaliser_version TEXT NOT NULL DEFAULT '1',
  PRIMARY KEY(snapshot_id, page_id),
  FOREIGN KEY(snapshot_id) REFERENCES crawl_runs(snapshot_id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS passages (
  snapshot_id TEXT NOT NULL,
  passage_id TEXT NOT NULL,
  page_id TEXT NOT NULL,
  page_title TEXT NOT NULL,
  page_version INTEGER NOT NULL,
  page_url TEXT NOT NULL,
  ancestor_path TEXT NOT NULL,
  heading_path TEXT NOT NULL,
  ordinal INTEGER NOT NULL,
  text TEXT NOT NULL,
  sha256 TEXT NOT NULL,
  PRIMARY KEY(snapshot_id, passage_id),
  FOREIGN KEY(snapshot_id, page_id) REFERENCES pages(snapshot_id, page_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS ix_passages_snapshot ON passages(snapshot_id, page_title, page_id, ordinal);
-- Cached answers moved to the answer service.
DROP TABLE IF EXISTS response_cache;
"""


class SnapshotCatalogue:
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as con:
            con.executescript(SCHEMA)
            page_columns = {row[1] for row in con.execute("PRAGMA table_info(pages)")}
            if "normaliser_version" not in page_columns:
                con.execute("ALTER TABLE pages ADD COLUMN normaliser_version TEXT NOT NULL DEFAULT '1'")

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        con = sqlite3.connect(self.path)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys=ON")
        try:
            yield con
            con.commit()
        finally:
            con.close()

    @staticmethod
    def snapshot_id(pages: list[PageDocument]) -> str:
        rows = sorted((page.page_id, page.version, page.text_sha256) for page in pages)
        return sha256_hex(canonical_json({"normaliser_version": NORMALISER_VERSION, "pages": rows}))

    def save_snapshot(
        self,
        pages: list[PageDocument],
        root_folder_id: str,
        crawl_log: list[dict[str, Any]],
        max_chars: int = 1200,
    ) -> str:
        snapshot_id = self.snapshot_id(pages)
        now = datetime.now(timezone.utc).isoformat()
        log_json = json.dumps(crawl_log, ensure_ascii=False, separators=(",", ":"))
        with self._connect() as con:
            con.execute(
                "INSERT OR IGNORE INTO crawl_runs VALUES (?,?,?,?,?,?)",
                (snapshot_id, now, now, root_folder_id, len(pages), log_json),
            )
            for page in sorted(pages, key=lambda p: p.page_id):
                con.execute(
                    """INSERT OR IGNORE INTO pages
                       (snapshot_id,page_id,title,version,last_modified,parent_id,ancestor_path,
                        web_url,storage_body,text,text_sha256,normaliser_version)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        snapshot_id,
                        page.page_id,
                        page.title,
                        page.version,
                        page.last_modified,
                        page.parent_id,
                        page.ancestor_path,
                        page.web_url,
                        page.storage_body,
                        page.text,
                        page.text_sha256,
                        NORMALISER_VERSION,
                    ),
                )
                for item in split_passages(page.text, max_chars):
                    con.execute(
                        "INSERT OR IGNORE INTO passages VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                        (
                            snapshot_id,
                            f"{page.page_id}:{page.version}:{item.ordinal}",
                            page.page_id,
                            page.title,
                            page.version,
                            page.web_url,
                            page.ancestor_path,
                            item.heading_path,
                            item.ordinal,
                            item.text,
                            item.sha256,
                        ),
                    )
        return snapshot_id

    def latest_snapshot(self) -> str | None:
        with self._connect() as con:
            row = con.execute(
                "SELECT snapshot_id FROM crawl_runs ORDER BY completed_at DESC, snapshot_id DESC LIMIT 1"
            ).fetchone()
        return str(row[0]) if row else None

    def snapshots(self) -> list[dict[str, Any]]:
        with self._connect() as con:
            rows = con.execute(
                "SELECT * FROM crawl_runs ORDER BY completed_at DESC, snapshot_id DESC"
            ).fetchall()
        return [dict(row) for row in rows]

    def retain_only(self, snapshot_id: str) -> None:
        """Keep a single current snapshot; older pages and passages cascade away."""
        with self._connect() as con:
            exists = con.execute("SELECT 1 FROM crawl_runs WHERE snapshot_id=?", (snapshot_id,)).fetchone()
            if not exists:
                raise ValueError(f"Snapshot {snapshot_id} does not exist.")
            con.execute("DELETE FROM crawl_runs WHERE snapshot_id<>?", (snapshot_id,))

    def passages(self, snapshot_id: str) -> list[Passage]:
        with self._connect() as con:
            rows = con.execute(
                """SELECT * FROM passages WHERE snapshot_id=?
                   ORDER BY page_title COLLATE NOCASE, page_id, ordinal""",
                (snapshot_id,),
            ).fetchall()
        return [Passage(**dict(row)) for row in rows]

    def page(self, snapshot_id: str, page_id: str) -> dict[str, Any] | None:
        with self._connect() as con:
            row = con.execute(
                "SELECT * FROM pages WHERE snapshot_id=? AND page_id=?", (snapshot_id, page_id)
            ).fetchone()
        return dict(row) if row else None

    def reusable_page(self, page_id: str, version: int) -> PageDocument | None:
        """Return a stored copy of an unchanged page so the crawl can skip its body."""
        with self._connect() as con:
            row = con.execute(
                """SELECT p.* FROM pages p JOIN crawl_runs r ON r.snapshot_id=p.snapshot_id
                   WHERE p.page_id=? AND p.version=? AND p.normaliser_version=?
                   ORDER BY r.completed_at DESC LIMIT 1""",
                (page_id, version, NORMALISER_VERSION),
            ).fetchone()
        if not row:
            return None
        data = dict(row)
        del data["snapshot_id"], data["normaliser_version"]
        return PageDocument(**data)
