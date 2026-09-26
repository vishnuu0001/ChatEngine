from __future__ import annotations


class NoSnapshotError(RuntimeError):
    def __init__(self) -> None:
        super().__init__("No snapshot exists. Run sync first.")


class SnapshotNotIndexedError(LookupError):
    def __init__(self, snapshot_id: str) -> None:
        super().__init__(
            f"Snapshot {snapshot_id} has not been indexed in the vector database. Run sync again."
        )


class QueryRejectedError(ValueError):
    pass


class VectorStoreError(RuntimeError):
    pass
