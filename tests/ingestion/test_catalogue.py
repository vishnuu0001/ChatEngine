from __future__ import annotations

from chatengine.ingestion.catalogue import SnapshotCatalogue
from tests.factories import make_page


def test_retain_only_removes_old_snapshots(catalogue: SnapshotCatalogue) -> None:
    old = catalogue.save_snapshot([make_page("10", "Old", "Old content.", 1)], "root", [])
    current = catalogue.save_snapshot([make_page("10", "Current", "Current content.", 2)], "root", [])

    catalogue.retain_only(current)

    assert [row["snapshot_id"] for row in catalogue.snapshots()] == [current]
    assert catalogue.page(old, "10") is None
    assert catalogue.passages(old) == []


def test_snapshot_id_ignores_page_order(catalogue: SnapshotCatalogue) -> None:
    pages = [make_page("1", "A", "Alpha."), make_page("2", "B", "Beta.")]
    assert SnapshotCatalogue.snapshot_id(pages) == SnapshotCatalogue.snapshot_id(list(reversed(pages)))


def test_passage_ids_are_page_version_ordinal(catalogue: SnapshotCatalogue) -> None:
    snapshot = catalogue.save_snapshot(
        [make_page("10", "SLA", "The SLA target is 45 minutes.", 3)], "root", []
    )
    assert [p.passage_id for p in catalogue.passages(snapshot)] == ["10:3:0"]


def test_reusable_page_returns_stored_copy(catalogue: SnapshotCatalogue) -> None:
    page = make_page("10", "SLA", "The SLA target is 45 minutes.", 4)
    catalogue.save_snapshot([page], "root", [])

    assert catalogue.reusable_page("10", 4) == page
    assert catalogue.reusable_page("10", 5) is None
