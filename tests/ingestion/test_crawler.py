from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest

from chatengine.ingestion.catalogue import SnapshotCatalogue
from chatengine.ingestion.confluence import ConfluenceClient, ConfluencePermissionError
from chatengine.ingestion.crawler import ConfluenceCrawler
from chatengine.ingestion.settings import IngestionSettings
from tests.ingestion.conftest import ingestion_settings

Handler = Any


def respond(
    request: httpx.Request, status: int, payload: dict[str, Any], headers: dict[str, str] | None = None
) -> httpx.Response:
    return httpx.Response(status, json=payload, headers=headers, request=request)


def client_for(settings: IngestionSettings, handler: Handler) -> ConfluenceClient:
    http = httpx.Client(base_url=settings.confluence_base_url, transport=httpx.MockTransport(handler))
    return ConfluenceClient(settings, client=http, sleep=lambda _: None)


def test_bfs_nested_pagination_retry_cycle_and_unsupported(
    catalogue: SnapshotCatalogue, tmp_path: Path
) -> None:
    calls: dict[str, int] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        key = request.url.path + ("?cursor=next" if request.url.params.get("cursor") == "next" else "")
        calls[key] = calls.get(key, 0) + 1
        path = request.url.path
        if path == "/wiki/api/v2/folders/425985":
            return respond(request, 200, {"id": "425985", "title": "Root"})
        if path == "/wiki/api/v2/folders/425985/direct-children":
            if calls[key] == 1:
                return respond(request, 429, {}, {"Retry-After": "0"})
            if request.url.params.get("cursor") == "next":
                return respond(
                    request, 200, {"results": [{"id": "p1", "type": "page", "title": "Page 1"}], "_links": {}}
                )
            return respond(
                request,
                200,
                {
                    "results": [
                        {"id": "f1", "type": "folder", "title": "F1"},
                        {"id": "w1", "type": "whiteboard", "title": "Skip"},
                    ],
                    "_links": {"next": "/wiki/api/v2/folders/425985/direct-children?cursor=next"},
                },
            )
        children = {
            "/wiki/api/v2/folders/f1/direct-children": [{"id": "f2", "type": "folder", "title": "F2"}],
            "/wiki/api/v2/folders/f2/direct-children": [{"id": "f3", "type": "folder", "title": "F3"}],
            "/wiki/api/v2/folders/f3/direct-children": [{"id": "p2", "type": "page", "title": "Page 2"}],
            "/wiki/api/v2/pages/p1/direct-children": [{"id": "p2", "type": "page", "title": "Page 2"}],
            "/wiki/api/v2/pages/p2/direct-children": [{"id": "p1", "type": "page", "title": "Page 1"}],
        }
        if path in children:
            return respond(request, 200, {"results": children[path], "_links": {}})
        if path in {"/wiki/api/v2/pages/p1", "/wiki/api/v2/pages/p2"}:
            page_id = path.rsplit("/", 1)[-1]
            title = "Page 1" if page_id == "p1" else "Page 2"
            body = (
                {"storage": {"value": f"<h1>{title}</h1><p>Port data.</p>"}}
                if request.url.params.get("body-format")
                else {}
            )
            return respond(
                request,
                200,
                {
                    "id": page_id,
                    "title": title,
                    "version": {"number": 1, "createdAt": "2026-01-01T00:00:00Z"},
                    "body": body,
                    "_links": {"webui": f"/wiki/{page_id}"},
                },
            )
        if path in {"/wiki/api/v2/pages/p1/attachments", "/wiki/api/v2/pages/p2/attachments"}:
            return respond(request, 200, {"results": [], "_links": {}})
        raise AssertionError(f"unexpected request {request.url}")

    settings = ingestion_settings(tmp_path)
    pages, log = ConfluenceCrawler(client_for(settings, handler), catalogue, settings).crawl()

    assert sorted(page.page_id for page in pages) == ["p1", "p2"]
    assert sum(item["status"].startswith("skipped: cycle") for item in log) >= 1
    assert any(item["status"] == "skipped: unsupported type" for item in log)
    assert calls["/wiki/api/v2/folders/425985/direct-children"] == 2


def test_permission_error_does_not_disclose_credentials(tmp_path: Path) -> None:
    settings = ingestion_settings(
        tmp_path, CONFLUENCE_EMAIL="secret@example.com", CONFLUENCE_API_TOKEN="super-secret-token"
    )
    client = client_for(settings, lambda request: respond(request, 403, {}))

    with pytest.raises(ConfluencePermissionError) as error:
        client.folder("425985")

    assert "super-secret-token" not in str(error.value)
    assert "token" in str(error.value).lower()


def test_sync_preflight_reports_permission_before_opaque_folder_404(
    catalogue: SnapshotCatalogue, tmp_path: Path
) -> None:
    requested: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested.append(request.url.path)
        if request.url.path == "/wiki/rest/api/content/425985":
            return respond(request, 403, {"message": "forbidden"})
        return respond(request, 404, {})

    settings = ingestion_settings(tmp_path)
    with pytest.raises(ConfluencePermissionError, match="configured account"):
        ConfluenceCrawler(client_for(settings, handler), catalogue, settings).sync()

    assert requested == ["/wiki/rest/api/content/425985"]


def test_pdf_attachment_on_nested_page_is_indexed(
    catalogue: SnapshotCatalogue, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/wiki/api/v2/folders/425985":
            return respond(request, 200, {"id": "425985", "title": "Root"})
        if path == "/wiki/api/v2/folders/425985/direct-children":
            return respond(
                request, 200, {"results": [{"id": "p1", "type": "page", "title": "Documents"}], "_links": {}}
            )
        if path == "/wiki/api/v2/pages/p1":
            body = (
                {"storage": {"value": "<p>Parent page.</p>"}} if request.url.params.get("body-format") else {}
            )
            return respond(
                request,
                200,
                {
                    "id": "p1",
                    "title": "Documents",
                    "version": {"number": 1},
                    "body": body,
                    "_links": {"webui": "/wiki/p1"},
                },
            )
        if path == "/wiki/api/v2/pages/p1/attachments":
            attachment = {
                "id": "a1",
                "title": "Policy.pdf",
                "mediaType": "application/pdf",
                "fileSize": 10,
                "pageId": "p1",
                "downloadLink": "/download/a1",
                "version": {"number": 3},
            }
            return respond(request, 200, {"results": [attachment], "_links": {}})
        if path == "/wiki/download/a1":
            return httpx.Response(200, content=b"pdf-bytes", request=request)
        if path == "/wiki/api/v2/pages/p1/direct-children":
            return respond(request, 200, {"results": [], "_links": {}})
        raise AssertionError(f"unexpected request {request.url}")

    monkeypatch.setattr(
        "chatengine.ingestion.crawler.pdf_to_text", lambda data: "The PDF retention period is 10 years."
    )
    settings = ingestion_settings(tmp_path)

    pages, log = ConfluenceCrawler(client_for(settings, handler), catalogue, settings).crawl()

    pdf = next(page for page in pages if page.page_id == "attachment-a1")
    assert (pdf.title, pdf.version, pdf.parent_id) == ("Policy.pdf", 3, "p1")
    assert pdf.text == "The PDF retention period is 10 years."
    assert any(item["status"] == "fetched: PDF" for item in log)


def test_retry_after_http_date_is_honoured(tmp_path: Path) -> None:
    delays: list[float] = []
    attempts = iter(
        [
            (503, {"Retry-After": "Wed, 23 Sep 2026 10:00:07 GMT", "Date": "Wed, 23 Sep 2026 10:00:00 GMT"}),
            (200, {}),
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        status, headers = next(attempts)
        return respond(request, status, {"id": "425985"}, headers)

    settings = ingestion_settings(tmp_path)
    http = httpx.Client(base_url=settings.confluence_base_url, transport=httpx.MockTransport(handler))
    ConfluenceClient(settings, client=http, sleep=delays.append).folder("425985")

    assert delays == [7.0]
