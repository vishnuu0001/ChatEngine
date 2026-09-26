from __future__ import annotations

import io
import re
import unicodedata
from dataclasses import dataclass

from bs4 import BeautifulSoup, Tag
from pypdf import PdfReader

from chatengine.common.text import normalise_whitespace, sha256_hex

NORMALISER_VERSION = "2"
HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
TEXT_MACROS = {"status", "panel", "info", "note", "warning", "tip"}
SENTENCE_RE = re.compile(r"(?<=[.!?])(?:[\"')\]]*)\s+(?=[A-Z0-9])")


@dataclass(frozen=True)
class PassageText:
    ordinal: int
    heading_path: str
    text: str
    sha256: str


def _local_name(tag: Tag) -> str:
    return str(tag.name).lower().split(":")[-1]


def _attribute(tag: Tag, suffix: str) -> str:
    for key, value in tag.attrs.items():
        if str(key).lower().split(":")[-1] == suffix:
            return str(value)
    return ""


def _plain_text(tag: Tag) -> str:
    return normalise_whitespace(tag.get_text(" ", strip=True))


def storage_to_text(storage_xhtml: str) -> str:
    # html.parser keeps the CDATA inside ac:plain-text-body. The lxml HTML parser
    # drops that payload for unknown namespaced elements.
    soup = BeautifulSoup(storage_xhtml or "", "html.parser")
    for unwanted in soup.find_all(["script", "style"]):
        unwanted.decompose()

    blocks: list[str] = []

    def visit(node: Tag) -> None:
        name = _local_name(node)
        if name == "structured-macro":
            macro = _attribute(node, "name").casefold()
            if macro in {"code", "noformat"}:
                body = next(
                    (
                        c
                        for c in node.find_all(True)
                        if isinstance(c, Tag) and _local_name(c) == "plain-text-body"
                    ),
                    None,
                )
                raw = (body or node).get_text("", strip=False)
                blocks.append(f"```\n{unicodedata.normalize('NFC', raw).strip()}\n```")
                return
            if macro in TEXT_MACROS:
                if text := _plain_text(node):
                    blocks.append(text)
                return
        if name in HEADING_TAGS:
            if text := _plain_text(node):
                # Keep the source level so a section heading stays in the searchable
                # path of passages that sit below its child headings.
                blocks.append(f"{'#' * int(name[1])} {text}")
            return
        if name == "li":
            if text := _plain_text(node):
                blocks.append(f"- {text}")
            return
        if name == "tr":
            cells = [
                _plain_text(cell)
                for cell in node.find_all(["th", "td"], recursive=False)
                if isinstance(cell, Tag)
            ]
            if cells:
                blocks.append(" | ".join(cells))
            return
        if name in {"p", "pre", "blockquote"}:
            if text := _plain_text(node):
                blocks.append(text)
            return
        for child in node.children:
            if isinstance(child, Tag):
                visit(child)

    visit(soup.body or soup)
    return normalise_whitespace("\n\n".join(blocks))


def pdf_to_text(pdf_bytes: bytes) -> str:
    """Extract PDF text in page order with fixed settings. Scanned PDFs yield no text."""
    reader = PdfReader(io.BytesIO(pdf_bytes), strict=False)
    if reader.is_encrypted:
        try:
            decrypted = reader.decrypt("") != 0
        except Exception as exc:
            raise ValueError("encrypted PDF requires a password") from exc
        if not decrypted:
            raise ValueError("encrypted PDF requires a password")
    pages = [(page.extract_text() or "") for page in reader.pages]
    return normalise_whitespace("\n\n".join(pages))


def _split_oversized(paragraph: str, limit: int) -> list[str]:
    sentences = [s.strip() for s in SENTENCE_RE.split(paragraph) if s.strip()]
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        if len(sentence) > limit:
            if current:
                chunks.append(current)
                current = ""
            # A single sentence over the hard limit cannot satisfy both rules. Keeping it
            # whole means evidence is never cut mid-sentence.
            chunks.append(sentence)
        elif not current:
            current = sentence
        elif len(current) + 1 + len(sentence) <= limit:
            current += " " + sentence
        else:
            chunks.append(current)
            current = sentence
    if current:
        chunks.append(current)
    return chunks


def split_passages(text: str, max_chars: int = 1200) -> list[PassageText]:
    blocks = [block.strip() for block in re.split(r"\n\s*\n", normalise_whitespace(text)) if block.strip()]
    passages: list[PassageText] = []
    heading_stack: list[tuple[int, str]] = []
    heading = ""
    pending: list[str] = []

    def flush() -> None:
        if not pending:
            return
        content = normalise_whitespace("\n\n".join(pending))
        passages.append(PassageText(len(passages), heading, content, sha256_hex(content)))
        pending.clear()

    for block in blocks:
        heading_match = re.fullmatch(r"(#{1,6})\s+(.+)", block)
        if heading_match:
            flush()
            level = len(heading_match.group(1))
            heading_stack = [entry for entry in heading_stack if entry[0] < level]
            heading_stack.append((level, heading_match.group(2).strip()))
            heading = " / ".join(title for _, title in heading_stack)
            continue
        for chunk in _split_oversized(block, max_chars):
            candidate = normalise_whitespace("\n\n".join([*pending, chunk]))
            if pending and len(candidate) > max_chars:
                flush()
            pending.append(chunk)
            if len(chunk) > max_chars:
                flush()
    flush()
    return passages
