from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from chatengine.common.models import RetrievalMatch
from chatengine.common.text import normalise_evidence_whitespace

SYSTEM_PROMPT = """You are a precise assistant. Answer the QUESTION using ONLY the numbered passages
provided. You have no other knowledge; ignore anything you know that is not in the
passages.
Write the answer in clear, natural, well-organised language in your own words.
Rules:
1. Every sentence you write must be fully supported by one or more passages. For
   each sentence, give the passage IDs that support it and one short supporting
   quote copied EXACTLY, character for character, from one of those passages.
2. Copy numbers, names, dates, versions, IDs, commands, URLs and code exactly as
   they appear in the passages. Never round, convert or reformat them.
3. Do not add facts, reasons, recommendations or conclusions that the passages do
   not state. Do not fill gaps with assumptions.
4. If the passages only partly answer the question, answer the supported part and
   use "not_covered" for one brief statement of the specific requested information
   that is missing. Never mention verification, grounding, thresholds, retries,
   citations, passage selection, or discarded answer text in "not_covered".
5. If the passages do not answer the question at all, set "found" to false and
   leave "sentences" empty.
6. If passages conflict, say so and cite both.
7. Answer exactly what the QUESTION asks and prefer the shortest sufficient answer.
   If it asks for an example, give one clear directly relevant example unless it
   requests more. Do not inventory neighboring concepts, examples, methods, or
   types merely because they occur in the same passage.
8. Put each natural-language sentence in its own sentences item. Include relevant
   code exactly as inline code within the sentence that explains it.
9. Use partial-match passages only when they add information that directly answers
   the QUESTION; do not add merely related material.
10. At least 60 percent of each sentence's meaningful words must occur verbatim in
    its cited passages. Prefer the passage's wording, code and identifiers over
    synonyms or inferred descriptions.
11. When the QUESTION requests an example or usage detail, begin it with the exact
    relevant code, command, call, output, or quoted wording from the passage, then
    add only the minimum explanation needed. The same exact source text must be
    used as the evidence_quote.
12. Set format to "paragraph" for source prose, "bullet" for list or slide-bullet
    details, and "code" for exact code or command lines. Preserve the source's
    presentation order. A "code" item's text must contain only exact source code
    or commands and no explanatory prose. Put any explanation in a separate
    "paragraph" or "bullet" item.
13. Output only JSON matching the schema. No text outside the JSON."""

COVERAGE_INSTRUCTION = (
    "QUESTION FOCUS: Answer only the requested concept. Use the highest-ranked directly relevant "
    "passage. When the question asks for an example, provide one minimal example and its result. "
    "Exclude adjacent examples, types, methods, and details that do not directly answer the question."
)

ANSWER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["found", "sentences", "not_covered"],
    "properties": {
        "found": {"type": "boolean"},
        "sentences": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["text", "passage_ids", "evidence_quote"],
                "properties": {
                    "text": {"type": "string"},
                    "passage_ids": {"type": "array", "items": {"type": "string"}},
                    "evidence_quote": {"type": "string"},
                    "format": {"type": "string", "enum": ["paragraph", "bullet", "code"]},
                },
            },
        },
        "not_covered": {"type": "string", "maxLength": 500},
    },
}

GENERATION_OPTIONS = {
    "temperature": 0,
    "top_k": 1,
    "top_p": 1,
    "seed": 42,
    "repeat_penalty": 1.0,
    "num_ctx": 8192,
}


class ModelUnavailableError(RuntimeError):
    pass


class ModelLockError(RuntimeError):
    pass


class InvalidModelOutputError(ValueError):
    pass


@dataclass(frozen=True)
class ModelIdentity:
    model: str
    digest: str


def canonicalise_citations(payload: dict[str, Any], matches: list[RetrievalMatch]) -> dict[str, Any]:
    """Resolve safe model aliases to stable passage ids before verification.

    A page or attachment id is accepted only when it identifies one retrieved passage, or
    when the exact evidence quote picks one passage out of several from that page. Unknown
    and ambiguous ids stay unchanged so the verifier rejects them.
    """
    by_alias: dict[str, list[RetrievalMatch]] = {}
    for index, match in enumerate(matches, 1):
        for alias in (f"P{index}", f"[P{index}]", match.passage.page_id):
            by_alias.setdefault(alias, []).append(match)
    sentences = payload.get("sentences")
    if not isinstance(sentences, list):
        return payload

    canonical: list[Any] = []
    for item in sentences:
        if not isinstance(item, dict) or not isinstance(item.get("passage_ids"), list):
            canonical.append(item)
            continue
        quote = normalise_evidence_whitespace(str(item.get("evidence_quote", "")))
        resolved: list[Any] = []
        for supplied in item["passage_ids"]:
            if not isinstance(supplied, str):
                resolved.append(supplied)
                continue
            exact = next((m for m in matches if m.passage.passage_id == supplied), None)
            candidates = [exact] if exact else by_alias.get(supplied.strip(), [])
            if len(candidates) > 1 and quote:
                candidates = [m for m in candidates if quote in normalise_evidence_whitespace(m.passage.text)]
            resolved.append(candidates[0].passage.passage_id if len(candidates) == 1 else supplied)
        canonical.append({**item, "passage_ids": resolved})
    return {**payload, "sentences": canonical}


def build_user_message(matches: list[RetrievalMatch], question: str, failure_block: str = "") -> str:
    parts: list[str] = []
    for index, match in enumerate(matches, 1):
        p = match.passage
        parts.append(
            f"[P{index}] (passage_id: {p.passage_id} | page: {p.page_title} | id: {p.page_id} "
            f"| v{p.page_version} | path: {p.ancestor_path})\n"
            f"matched words: {', '.join(match.matched_words)}\n{p.text}"
        )
    parts.append(f"QUESTION: {question}")
    parts.append(COVERAGE_INSTRUCTION)
    if failure_block:
        parts.append(failure_block)
    return "\n\n".join(parts)


class OllamaClient:
    def __init__(
        self,
        host: str,
        model: str,
        lock_path: Path,
        *,
        timeout: float = 120.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.model = model
        self._lock_path = lock_path
        self._http = httpx.AsyncClient(base_url=host.rstrip("/"), timeout=timeout, transport=transport)

    async def aclose(self) -> None:
        await self._http.aclose()

    async def _installed_models(self) -> list[dict[str, Any]]:
        try:
            response = await self._http.get("/api/tags")
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise ModelUnavailableError("Ollama is not reachable.") from exc
        models: list[dict[str, Any]] = response.json().get("models", [])
        return models

    async def ping(self) -> None:
        await self._installed_models()

    async def model_identity(self, *, allow_model_change: bool = False) -> ModelIdentity:
        found = next(
            (m for m in await self._installed_models() if self.model in (m.get("name"), m.get("model"))),
            None,
        )
        if not found or not found.get("digest"):
            raise ModelUnavailableError(f"Ollama model {self.model!r} is unavailable or has no digest.")
        identity = ModelIdentity(self.model, str(found["digest"]))
        self._check_lock(identity, allow_model_change)
        return identity

    def _check_lock(self, identity: ModelIdentity, allow_model_change: bool) -> None:
        locked = None
        if self._lock_path.exists() and self._lock_path.read_text(encoding="utf-8").strip():
            locked = json.loads(self._lock_path.read_text(encoding="utf-8"))
        changed = locked is not None and (locked.get("model"), locked.get("digest")) != (
            identity.model,
            identity.digest,
        )
        if changed and not allow_model_change:
            raise ModelLockError(
                "Ollama model digest differs from model.lock. "
                "Use --allow-model-change only after reviewing the replacement model."
            )
        if locked is None or allow_model_change:
            self._lock_path.parent.mkdir(parents=True, exist_ok=True)
            record = json.dumps(
                {"model": identity.model, "digest": identity.digest}, sort_keys=True, separators=(",", ":")
            )
            self._lock_path.write_text(record + "\n", encoding="utf-8")

    async def answer(
        self, matches: list[RetrievalMatch], question: str, failure_block: str = ""
    ) -> dict[str, Any]:
        request = {
            "model": self.model,
            "stream": False,
            # Qwen thinking models otherwise put their reasoning in a separate field and can
            # leave the content empty or truncated despite the JSON schema.
            "think": False,
            "format": ANSWER_SCHEMA,
            "options": GENERATION_OPTIONS,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_message(matches, question, failure_block)},
            ],
        }
        try:
            response = await self._http.post("/api/chat", json=request)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise ModelUnavailableError("Ollama generation request failed.") from exc
        content = response.json().get("message", {}).get("content", "")
        try:
            payload = json.loads(content)
        except (TypeError, json.JSONDecodeError) as exc:
            raise InvalidModelOutputError("Ollama returned invalid JSON.") from exc
        if not isinstance(payload, dict):
            raise InvalidModelOutputError("Ollama returned JSON that is not an object.")
        return canonicalise_citations(payload, matches)
