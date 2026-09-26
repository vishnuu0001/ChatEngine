"""Services may depend on chatengine.common but never on each other."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

PACKAGE = Path(__file__).parents[1] / "src" / "chatengine"
SERVICES = ("frontend", "gateway", "ingestion", "retrieval", "answer")


def chatengine_subpackages(path: Path) -> set[str]:
    """Return the top-level chatengine subpackages a module imports, e.g. {"common"}."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.append(node.module)
    return {name.split(".")[1] for name in names if name.startswith("chatengine.")}


@pytest.mark.parametrize("service", SERVICES)
def test_service_imports_only_itself_and_common(service: str) -> None:
    violations = [
        f"{path.relative_to(PACKAGE)} imports chatengine.{package}"
        for path in (PACKAGE / service).rglob("*.py")
        for package in chatengine_subpackages(path) - {"common", service}
    ]
    assert violations == []


def test_common_does_not_import_services() -> None:
    for path in (PACKAGE / "common").rglob("*.py"):
        assert chatengine_subpackages(path) <= {"common"}, path
