"""Breadth-first crawl of the configured Confluence folder tree into a snapshot."""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, replace
from typing import Any
from urllib.parse import urljoin

from chatengine.common.text import sha256_hex
from chatengine.ingestion.catalogue import SnapshotCatalogue
from chatengine.ingestion.confluence import ConfluenceClient
from chatengine.ingestion.models import PageDocument
from chatengine.ingestion.normalise import pdf_to_text, storage_to_text
from chatengine.ingestion.settings import IngestionSettings

LOG = logging.getLogger(__name__)
SUPPORTED_TYPES = {"folder", "page"}

CrawlLog = list[dict[str, Any]]


@dataclass(frozen=True)
class _QueueItem:
    content_type: str
    content_id: str
    parent_id: str | None
    path: tuple[str, ...]


class ConfluenceCrawler:
    def __init__(
        self, client: ConfluenceClient, catalogue: SnapshotCatalogue, settings: IngestionSettings
    ) -> None:
        self._client = client
        self._catalogue = catalogue
        self._settings = settings

    def sync(self) -> str:
        root_id = self._settings.confluence_root_folder_id
        self._client.verify_root_access(root_id)
        pages, crawl_log = self.crawl()
        return self._catalogue.save_snapshot(pages, root_id, crawl_log, self._settings.max_passage_chars)

    def crawl(self) -> tuple[list[PageDocument], CrawlLog]:
        root_id = self._settings.confluence_root_folder_id
        root = self._client.folder(root_id)
        root_title = str(root.get("title") or f"folder:{root_id}")
        queue = deque([_QueueItem("folder", root_id, None, (root_title,))])
        visited: set[str] = set()
        documents: list[PageDocument] = []
        crawl_log: CrawlLog = []

        while queue:
            item = queue.popleft()
            visit_key = f"{item.content_type}:{item.content_id}"
            if visit_key in visited:
                crawl_log.append(
                    {
                        "id": item.content_id,
                        "type": item.content_type,
                        "status": "skipped: cycle or duplicate",
                    }
                )
                continue
            visited.add(visit_key)

            path = item.path
            if item.content_type == "page":
                page, status = self._fetch_page(item)
                path = (*item.path[:-1], page.title)
                documents.append(page)
                crawl_log.append({"id": item.content_id, "type": "page", "status": status})
                documents.extend(self._pdf_attachments(page, path, crawl_log))

            children, method = self._client.direct_children(item.content_type, item.content_id)
            crawl_log.append(
                {
                    "id": item.content_id,
                    "type": item.content_type,
                    "status": "children listed",
                    "method": method,
                }
            )
            for child in children:
                child_id = str(child.get("id", ""))
                child_type = str(child.get("type", "")).casefold()
                if not child_id or child_type not in SUPPORTED_TYPES:
                    crawl_log.append(
                        {
                            "id": child_id,
                            "type": child_type or "unknown",
                            "status": "skipped: unsupported type",
                        }
                    )
                    continue
                title = str(child.get("title") or f"{child_type}:{child_id}")
                queue.append(_QueueItem(child_type, child_id, item.content_id, (*path, title)))

        documents.sort(key=lambda page: (page.title.casefold(), page.page_id))
        return documents, crawl_log

    def _fetch_page(self, item: _QueueItem) -> tuple[PageDocument, str]:
        meta = self._client.page(item.content_id, body=False)
        version = int(meta.get("version", {}).get("number", 0))
        reusable = self._catalogue.reusable_page(item.content_id, version)
        data = meta if reusable else self._client.page(item.content_id, body=True)
        title = str(data.get("title") or item.path[-1])
        ancestor_path = " / ".join(item.path[:-1])
        web_url = urljoin(
            self._settings.confluence_base_url,
            data.get("_links", {}).get("webui") or self._fallback_url(item.content_id),
        )

        if reusable:
            page = replace(
                reusable,
                title=title,
                last_modified=str(meta.get("version", {}).get("createdAt", reusable.last_modified)),
                parent_id=item.parent_id,
                ancestor_path=ancestor_path,
                web_url=web_url,
            )
            return page, "reused: unchanged version"

        storage = data.get("body", {}).get("storage", {})
        storage_body = storage.get("value", "") if isinstance(storage, dict) else ""
        text = storage_to_text(storage_body)
        page = PageDocument(
            page_id=item.content_id,
            title=title,
            version=version,
            last_modified=str(data.get("version", {}).get("createdAt", "")),
            parent_id=item.parent_id,
            ancestor_path=ancestor_path,
            web_url=web_url,
            storage_body=storage_body,
            text=text,
            text_sha256=sha256_hex(text),
        )
        return page, "fetched"

    def _fallback_url(self, page_id: str) -> str:
        if self._settings.confluence_space_key:
            return f"/wiki/spaces/{self._settings.confluence_space_key}/pages/{page_id}"
        return f"/wiki/pages/viewpage.action?pageId={page_id}"

    def _pdf_attachments(
        self, parent: PageDocument, page_path: tuple[str, ...], crawl_log: CrawlLog
    ) -> list[PageDocument]:
        documents: list[PageDocument] = []
        for attachment in self._client.page_attachments(parent.page_id):
            attachment_id = str(attachment.get("id", ""))
            title = str(attachment.get("title") or f"attachment:{attachment_id}")
            entry = {"id": attachment_id, "type": "attachment"}
            media_type = str(attachment.get("mediaType") or "").casefold()
            if media_type != "application/pdf" and not title.casefold().endswith(".pdf"):
                crawl_log.append({**entry, "status": "skipped: unsupported media type"})
                continue
            version = int(attachment.get("version", {}).get("number", 0))
            document_id = f"attachment-{attachment_id}"
            reusable = self._catalogue.reusable_page(document_id, version)
            if reusable:
                documents.append(reusable)
                crawl_log.append({**entry, "status": "reused: unchanged PDF"})
                continue
            try:
                text = pdf_to_text(self._client.attachment_bytes(attachment))
            except Exception as exc:
                # One unreadable attachment must not abort the whole crawl.
                LOG.warning("PDF attachment %s could not be indexed: %s", attachment_id, type(exc).__name__)
                crawl_log.append(
                    {**entry, "status": f"skipped: PDF extraction failed ({type(exc).__name__})"}
                )
                continue
            if not text:
                crawl_log.append({**entry, "status": "skipped: PDF has no extractable text"})
                continue
            web_link = (
                attachment.get("webuiLink") or attachment.get("_links", {}).get("webui") or parent.web_url
            )
            documents.append(
                PageDocument(
                    page_id=document_id,
                    title=title,
                    version=version,
                    last_modified=str(
                        attachment.get("version", {}).get("createdAt") or attachment.get("createdAt") or ""
                    ),
                    parent_id=parent.page_id,
                    ancestor_path=" / ".join(page_path),
                    web_url=urljoin(self._settings.confluence_base_url, str(web_link)),
                    storage_body="",
                    text=text,
                    text_sha256=sha256_hex(text),
                )
            )
            crawl_log.append({**entry, "status": "fetched: PDF"})
        return documents
