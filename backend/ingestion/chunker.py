"""Chunking, section-aware.

Plain fixed-size splitting would cut across section boundaries and produce chunks
that mix two unrelated procedures — bad for retrieval precision and worse for
citations, since the chunk can no longer be attributed to one section. So the text
is first divided at headings, then each section is split to CHUNK_SIZE. Every
chunk carries the heading it came from, which becomes part of its citation.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import settings
from ingestion.parsers import ParsedDocument

LOGGER = logging.getLogger(__name__)

# "## 4.2 Forklift operation" (markdown) or "4.2 Forklift operation" (typical SOP)
_MD_HEADING_RE = re.compile(r"^(#{1,4})\s+(.{1,120})$")

# The numbered form is deliberately strict. SOPs number their *clauses* too
# ("3.3 Forklift horns must be sounded at every aisle intersection and before
# reversing."), and treating those as headings would shatter each section into
# dozens of one-clause fragments. Real headings are short noun phrases, so we cap
# the length and reject the punctuation that signals running prose.
_NUMBERED_HEADING_RE = re.compile(r"^((?:\d+\.){0,3}\d+)[.)]?\s+([A-Z][^.!?,;:]{2,58})$")
_MAX_NUMBERED_HEADING_WORDS = 9

# Rough characters-per-token ratio for English prose. Only used for reporting, so an
# approximation avoids pulling in a tokenizer per provider.
CHARS_PER_TOKEN = 4


@dataclass
class Chunk:
    chunk_index: int
    content: str
    page_number: int | None
    section: str | None
    token_count: int
    metadata: dict[str, Any]


def _looks_like_heading(line: str) -> str | None:
    stripped = line.strip()
    if not stripped or len(stripped) > 140:
        return None

    md = _MD_HEADING_RE.match(stripped)
    if md:
        return md.group(2).strip()

    numbered = _NUMBERED_HEADING_RE.match(stripped)
    if numbered:
        title = numbered.group(2).strip()
        if len(title.split()) <= _MAX_NUMBERED_HEADING_WORDS:
            return f"{numbered.group(1)} {title}"

    return None


def _split_into_sections(text: str) -> list[tuple[str | None, str]]:
    """Group lines under the most recent heading."""
    sections: list[tuple[str | None, list[str]]] = []
    current_heading: str | None = None
    current_lines: list[str] = []

    for line in text.splitlines():
        heading = _looks_like_heading(line)
        if heading is not None:
            if current_lines:
                sections.append((current_heading, current_lines))
                current_lines = []
            current_heading = heading
            # Keep the heading in the body too: it is useful retrieval signal and
            # makes a standalone chunk readable.
            current_lines.append(heading)
        else:
            current_lines.append(line)

    if current_lines:
        sections.append((current_heading, current_lines))

    return [(heading, "\n".join(lines)) for heading, lines in sections]


def _make_splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        # Prefer paragraph, then line, then sentence, then word boundaries.
        separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""],
        length_function=len,
        keep_separator=True,
    )


def chunk_document(parsed: ParsedDocument, *, filename: str, doc_type: str) -> list[Chunk]:
    splitter = _make_splitter()
    chunks: list[Chunk] = []
    index = 0

    for page in parsed.pages:
        if not page.text.strip():
            continue

        for section, body in _split_into_sections(page.text):
            if not body.strip():
                continue

            for piece in splitter.split_text(body):
                content = piece.strip()
                if len(content) < 30:
                    # Page furniture: headers, footers, stray page numbers.
                    continue

                chunks.append(
                    Chunk(
                        chunk_index=index,
                        content=content,
                        page_number=page.page_number,
                        section=section,
                        token_count=max(1, len(content) // CHARS_PER_TOKEN),
                        metadata={
                            "filename": filename,
                            "doc_type": doc_type,
                            **parsed.metadata,
                        },
                    )
                )
                index += 1

    LOGGER.debug("%s produced %d chunk(s)", filename, len(chunks))
    return chunks
