"""Confluence Cloud REST client with retry, pagination and the v1 CQL fallback."""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable, Iterator
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import urljoin

import httpx

from chatengine import __version__
from chatengine.ingestion.settings import IngestionSettings

LOG = logging.getLogger(__name__)
PAGE_SIZE = 250
MAX_BACKOFF_SECONDS = 30.0
PERMISSION_MESSAGE = (
    "Confluence rejected the configured account. Verify that CONFLUENCE_EMAIL matches the token owner, "
    "the API token is active and has Confluence read access, and the account has product access to "
    "the target site and permission to view the target space."
)


class ConfluencePermissionError(RuntimeError):
    pass


class ConfluenceClient:
    def __init__(
        self,
        settings: IngestionSettings,
        *,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        random_value: Callable[[], float] = random.random,
    ) -> None:
        self.settings = settings
        self._sleep = sleep
        self._random_value = random_value
        self._http = client or httpx.Client(
            base_url=settings.confluence_base_url,
            auth=(settings.confluence_email, settings.confluence_api_token.get_secret_value()),
            timeout=settings.request_timeout_seconds,
            headers={"Accept": "application/json", "User-Agent": f"StratIQ-ChatEngine/{__version__}"},
        )

    def close(self) -> None:
        self._http.close()

    def _retry_delay(self, response: httpx.Response, attempt: int) -> float:
        retry_after = response.headers.get("Retry-After")
        if retry_after:
            try:
                return max(0.0, float(retry_after))
            except ValueError:
                pass
            try:
                wait = parsedate_to_datetime(retry_after) - parsedate_to_datetime(response.headers["Date"])
                return max(0.0, wait.total_seconds())
            except (KeyError, TypeError, ValueError):
                pass
        return min(MAX_BACKOFF_SECONDS, (2.0**attempt) + self._random_value())

    def request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        attempt = 0
        while True:
            response = self._http.request(method, url, **kwargs)
            if response.status_code in {401, 403}:
                raise ConfluencePermissionError(PERMISSION_MESSAGE)
            retryable = response.status_code == 429 or response.status_code >= 500
            if not retryable or attempt >= self.settings.max_retries:
                response.raise_for_status()
                return response
            self._sleep(self._retry_delay(response, attempt))
            attempt += 1

    @staticmethod
    def _next_link(response: httpx.Response, payload: dict[str, Any]) -> str | None:
        next_url = payload.get("_links", {}).get("next")
        if next_url:
            return str(next_url)
        link_header: str = response.headers.get("Link", "")
        for part in link_header.split(","):
            if 'rel="next"' in part or "rel=next" in part:
                left = part.find("<")
                right = part.find(">", left + 1)
                if left >= 0 and right > left:
                    return part[left + 1 : right]
        return None

    def _paginate(self, url: str) -> Iterator[dict[str, Any]]:
        while url:
            response = self.request("GET", url, params=None if "?" in url else {"limit": PAGE_SIZE})
            payload = response.json()
            yield from payload.get("results", [])
            next_url = self._next_link(response, payload)
            url = urljoin(self.settings.confluence_base_url, next_url) if next_url else ""

    def folder(self, folder_id: str) -> dict[str, Any]:
        result: dict[str, Any] = self.request("GET", f"/wiki/api/v2/folders/{folder_id}").json()
        return result

    def verify_root_access(self, content_id: str) -> None:
        """Tell rejected credentials apart from the deliberately opaque v2 404."""
        try:
            self.request("GET", f"/wiki/rest/api/content/{content_id}", params={"expand": "space"})
        except httpx.HTTPStatusError as exc:
            # The legacy content endpoint does not represent folders consistently, so a 404
            # here proves nothing and the v2 folder lookup stays authoritative. Rejected
            # credentials were already raised as ConfluencePermissionError by request().
            if exc.response.status_code != 404:
                raise

    def page(self, page_id: str, *, body: bool) -> dict[str, Any]:
        params = {"body-format": "storage"} if body else None
        result: dict[str, Any] = self.request("GET", f"/wiki/api/v2/pages/{page_id}", params=params).json()
        return result

    def page_attachments(self, page_id: str) -> list[dict[str, Any]]:
        return list(self._paginate(f"/wiki/api/v2/pages/{page_id}/attachments"))

    def attachment_bytes(self, attachment: dict[str, Any]) -> bytes:
        link = attachment.get("downloadLink") or attachment.get("_links", {}).get("download")
        if not link:
            raise ValueError("attachment has no download link")
        # REST v2 returns download links rooted at /rest/api/... although Confluence Cloud
        # serves them below /wiki. Sent unchanged, the request reaches the site root and
        # fails with a misleading 404.
        link = str(link)
        if link.startswith("/") and not link.startswith("/wiki/"):
            link = "/wiki" + link
        limit = self.settings.max_attachment_bytes
        if int(attachment.get("fileSize") or 0) > limit:
            raise ValueError("attachment exceeds configured size limit")
        response = self.request("GET", link, follow_redirects=True)
        if len(response.content) > limit:
            raise ValueError("attachment exceeds configured size limit")
        return response.content

    def direct_children(self, content_type: str, content_id: str) -> tuple[list[dict[str, Any]], str]:
        try:
            children = list(self._paginate(f"/wiki/api/v2/{content_type}s/{content_id}/direct-children"))
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code not in {400, 404, 405, 501}:
                raise
            LOG.warning("v2 direct-children unavailable for %s %s; using v1 CQL", content_type, content_id)
            return self._cql_children(content_id), "v1-cql-ancestor"
        return children, "v2-direct-children"

    def _cql_children(self, content_id: str) -> list[dict[str, Any]]:
        url = "/wiki/rest/api/search"
        params: dict[str, Any] | None = {
            "cql": f"ancestor = {content_id}",
            "limit": 200,
            "expand": "content.ancestors,content.version",
        }
        results: list[dict[str, Any]] = []
        while url:
            payload = self.request("GET", url, params=params).json()
            for result in payload.get("results", []):
                content = result.get("content", result)
                ancestors = content.get("ancestors", [])
                # `ancestor =` matches every descendant; keep direct children only.
                if ancestors and str(ancestors[-1].get("id")) != str(content_id):
                    continue
                results.append(
                    {
                        "id": str(content.get("id", "")),
                        "title": content.get("title", ""),
                        "type": content.get("type", result.get("entityType", "page")),
                    }
                )
            next_url = payload.get("_links", {}).get("next")
            url = urljoin(self.settings.confluence_base_url, next_url) if next_url else ""
            params = None
        return results
