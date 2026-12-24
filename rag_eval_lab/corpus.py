"""Corpus loading and heading-aware chunking.

The corpus is Markdown. Chunks never cross a heading boundary, keep the heading
trail as metadata, and are the unit every retriever scores. Chunk ids are stable
across runs (file slug + index) so a gold label or a report can name one exactly.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
FENCE = re.compile(r"^```")
INCLUDE = re.compile(r"^\{\*\s*(.+?)\s*\*\}\s*$")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    source: str
    heading: str
    text: str
    ordinal: int
    metadata: dict[str, str] = field(default_factory=dict)

    @property
    def page(self) -> str:
        return self.source


def _strip_includes(line: str) -> str:
    """FastAPI docs embed source files as `{* ../../docs_src/x.py *}` markers."""
    match = INCLUDE.match(line.strip())
    if match:
        return f"[code sample: {match.group(1)}]"
    return line


def read_markdown(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def split_sections(markdown: str) -> list[tuple[str, str]]:
    """Split a page into (heading_trail, body) sections."""
    sections: list[tuple[str, list[str]]] = []
    trail: list[str] = []
    current: list[str] = []
    in_fence = False

    def flush() -> None:
        body = "\n".join(current).strip()
        if body:
            sections.append((" > ".join(trail) or "(intro)", body))

    for raw_line in markdown.splitlines():
        line = _strip_includes(raw_line)
        if FENCE.match(line):
            in_fence = not in_fence
            current.append(line)
            continue
        match = None if in_fence else HEADING.match(line)
        if match:
            flush()
            current = []
            level = len(match.group(1))
            title = match.group(2).strip()
            title = re.sub(r"\s*\{[^}]*\}\s*$", "", title)  # drop "# title { #anchor }"
            trail = trail[: level - 1] + [title]
            continue
        current.append(line)
    flush()
    return sections


def _window(text: str, max_chars: int, overlap: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    pieces: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            cut = text.rfind("\n\n", start, end)
            if cut > start + max_chars // 2:
                end = cut
        pieces.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [piece for piece in pieces if piece]


def load_corpus(corpus_dir: Path, max_chars: int = 900, overlap: int = 120) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(corpus_dir.glob("*.md")):
        if path.name.startswith("_"):
            continue
        source = path.stem.replace("__", "/") + ".md"
        for heading, body in split_sections(read_markdown(path)):
            for piece in _window(body, max_chars, overlap):
                ordinal = len(chunks)
                chunks.append(
                    Chunk(
                        chunk_id=f"{path.stem}#{ordinal}",
                        source=source,
                        heading=heading,
                        text=piece,
                        ordinal=ordinal,
                        metadata={"file": path.name},
                    )
                )
    return chunks
