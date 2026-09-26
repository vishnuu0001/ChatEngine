from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PageDocument:
    page_id: str
    title: str
    version: int
    last_modified: str
    parent_id: str | None
    ancestor_path: str
    web_url: str
    storage_body: str
    text: str
    text_sha256: str
