"""Command-line client for the running ChatEngine services."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import typer

from chatengine.common.http import ServiceClient, UpstreamError
from chatengine.common.settings import ServiceSettings

app = typer.Typer(no_args_is_help=True, help="Deterministic Confluence whole-word regex RAG.")

SnapshotOption = typer.Option(None, "--snapshot", help="Snapshot id; defaults to the latest one.")
LONG_TIMEOUT_SECONDS = 900.0


@contextmanager
def _service(name: str, timeout: float = 30.0) -> Iterator[ServiceClient]:
    settings = ServiceSettings()
    urls = {
        "ingestion": settings.ingestion_url,
        "retrieval": settings.retrieval_url,
        "answer": settings.answer_url,
    }
    client = ServiceClient(name, urls[name], settings.internal_token.get_secret_value(), timeout=timeout)
    try:
        yield client
    except UpstreamError as exc:
        typer.echo(f"{exc.service} service error ({exc.status_code}): {exc.detail}", err=True)
        raise typer.Exit(1) from exc
    finally:
        client.close()


def _print_json(value: Any) -> None:
    typer.echo(json.dumps(value, ensure_ascii=False, indent=2))


@app.command()
def sync() -> None:
    """Synchronise the configured Confluence folder into an immutable snapshot."""
    with _service("ingestion", LONG_TIMEOUT_SECONDS) as ingestion:
        result = ingestion.request("POST", "/sync").json()
    typer.echo(json.dumps(result, sort_keys=True))


@app.command()
def snapshots() -> None:
    """List stored snapshots, newest first."""
    with _service("ingestion") as ingestion:
        _print_json(ingestion.request("GET", "/snapshots").json())


@app.command("show-page")
def show_page(page_id: str, snapshot: str | None = SnapshotOption) -> None:
    """Print a stored page and its normalised text."""
    with _service("ingestion") as ingestion:
        if snapshot is None:
            rows = ingestion.request("GET", "/snapshots").json()
            if not rows:
                raise typer.BadParameter("No snapshot exists. Run sync first.")
            snapshot = rows[0]["snapshot_id"]
        _print_json(ingestion.request("GET", f"/snapshots/{snapshot}/pages/{page_id}").json())


@app.command()
def explain(question: str, snapshot: str | None = SnapshotOption) -> None:
    """Show the query words, regex patterns and ranked passages for a question."""
    with _service("retrieval") as retrieval:
        params = {"question": question, **({"snapshot_id": snapshot} if snapshot else {})}
        response = retrieval.request("GET", "/explain", params=params)
    if response.headers.get("content-type", "").startswith("application/json"):
        _print_json(response.json())
    else:
        typer.echo(response.text)


@app.command()
def ask(
    question: str,
    snapshot: str | None = SnapshotOption,
    allow_model_change: bool = typer.Option(False, "--allow-model-change"),
) -> None:
    """Answer a question from the snapshot with verified citations."""
    body = {"question": question, "snapshot_id": snapshot, "allow_model_change": allow_model_change}
    with _service("answer", LONG_TIMEOUT_SECONDS) as answer:
        typer.echo(answer.request("POST", "/ask", json=body).content.decode("utf-8"))


if __name__ == "__main__":
    app()
