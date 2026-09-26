from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from chatengine.ingestion.catalogue import SnapshotCatalogue
from chatengine.ingestion.settings import IngestionSettings


def ingestion_settings(tmp_path: Path, **overrides: Any) -> IngestionSettings:
    values: dict[str, Any] = {
        "CONFLUENCE_BASE_URL": "https://example.atlassian.net",
        "CONFLUENCE_EMAIL": "user@example.com",
        "CONFLUENCE_API_TOKEN": "secret",
        "CONFLUENCE_ROOT_FOLDER_ID": "425985",
        "CHATENGINE_DATABASE_PATH": tmp_path / "db.sqlite3",
    }
    values.update(overrides)
    return IngestionSettings(**values)


@pytest.fixture
def catalogue(tmp_path: Path) -> SnapshotCatalogue:
    return SnapshotCatalogue(tmp_path / "catalogue.sqlite3")
