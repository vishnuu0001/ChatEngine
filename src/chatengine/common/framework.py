from __future__ import annotations

from typing import Any

NOT_FOUND = "Not found in the Confluence content."
EMPTY_QUERY = "Please include specific words to search for."

FRAMEWORK_NAME = "StratIQ Deterministic Regex RAG"
FRAMEWORK_VERSION = "2.0.0"
SERVICES = ("frontend", "gateway", "ingestion", "retrieval", "answer")
PIPELINE_STAGES = (
    "confluence-recursive-ingestion",
    "deterministic-normalisation-and-chunking",
    "immutable-snapshot-persistence",
    "postgresql-pgvector-indexing",
    "query-word-extraction",
    "postgresql-pgvector-regex-retrieval",
    "deterministic-ranking",
    "ollama-grounded-generation",
    "sentence-verification",
    "single-correction-retry",
    "cited-response-rendering",
    "byte-response-cache",
)


def framework_manifest() -> dict[str, Any]:
    return {
        "name": FRAMEWORK_NAME,
        "version": FRAMEWORK_VERSION,
        "services": list(SERVICES),
        "stages": list(PIPELINE_STAGES),
        "ingestion": "Confluence pages and PDF attachments into immutable versioned snapshots",
        "retrieval": "whole-word regex over snapshot chunks in PostgreSQL/pgvector",
        "vector_similarity_used": False,
        "generation": "local Ollama with fixed deterministic options",
        "verification_required": True,
    }
