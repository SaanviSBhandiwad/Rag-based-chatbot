"""Document parsing for PDF / DOCX / TXT / Markdown.

Two things matter more here than raw text extraction:

* **Tables.** SOPs put their thresholds in tables ("max load 1,200 kg"). A parser
  that flattens a table into a stream of loose numbers destroys exactly the facts
  employees ask about, so tables are rendered as pipe-delimited rows with their
  header repeated, keeping each row self-describing after chunking.
* **Headings.** Retained as Markdown headings so the chunker can tag each chunk
  with the section it came from, which is what makes a citation like
  "Warehouse Safety SOP — section 4.2" possible.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

LOGGER = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".markdown"}


@dataclass
class ParsedPage:
    page_number: int | None
    text: str


@dataclass
class ParsedDocument:
    pages: list[ParsedPage] = field(default_factory=list)
    page_count: int | None = None
    metadata: dict = field(default_factory=dict)

    @property
    def is_empty(self) -> bool:
        return not any(p.text.strip() for p in self.pages)


class ParseError(RuntimeError):
    pass


def _table_to_text(table: list[list[str | None]]) -> str:
    """Render a table so each row still makes sense on its own after chunking."""
    rows = [
        [(cell or "").replace("\n", " ").strip() for cell in row]
        for row in table
        if row and any(cell and cell.strip() for cell in row)
    ]
    if not rows:
        return ""

    header, *body = rows
    header_line = " | ".join(header)

    if not body:
        return header_line

    lines = [header_line, "-" * min(len(header_line), 80)]
    lines.extend(" | ".join(row) for row in body)
    return "\n".join(lines)


def _parse_pdf(path: Path) -> ParsedDocument:
    pages: list[ParsedPage] = []

    try:
        import pdfplumber

        with pdfplumber.open(path) as pdf:
            for i, page in enumerate(pdf.pages, start=1):
                parts: list[str] = []

                text = page.extract_text() or ""
                if text.strip():
                    parts.append(text.strip())

                try:
                    for table in page.extract_tables() or []:
                        rendered = _table_to_text(table)
                        if rendered:
                            parts.append(f"[table]\n{rendered}")
                except Exception as exc:  # noqa: BLE001 - keep the page's text
                    LOGGER.debug("Table extraction failed on %s p%d: %s", path.name, i, exc)

                pages.append(ParsedPage(page_number=i, text="\n\n".join(parts)))

        doc = ParsedDocument(pages=pages, page_count=len(pages))
        if not doc.is_empty:
            return doc
        LOGGER.warning("pdfplumber found no text in %s; trying pypdf.", path.name)
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("pdfplumber failed on %s (%s); trying pypdf.", path.name, exc)

    # Fallback: pypdf handles some malformed files pdfplumber rejects.
    try:
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        pages = [
            ParsedPage(page_number=i, text=(page.extract_text() or "").strip())
            for i, page in enumerate(reader.pages, start=1)
        ]
        return ParsedDocument(pages=pages, page_count=len(pages))
    except Exception as exc:  # noqa: BLE001
        raise ParseError(f"Could not extract text from {path.name}: {exc}") from exc


def _parse_docx(path: Path) -> ParsedDocument:
    try:
        import docx
    except ImportError as exc:  # pragma: no cover
        raise ParseError("python-docx is not installed") from exc

    try:
        document = docx.Document(str(path))
    except Exception as exc:  # noqa: BLE001
        raise ParseError(f"Could not open {path.name}: {exc}") from exc

    parts: list[str] = []

    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if not text:
            continue

        style = (paragraph.style.name or "") if paragraph.style else ""
        if style.startswith("Heading"):
            # "Heading 2" -> "## "; anything deeper collapses to h4.
            try:
                level = min(int(style.split()[-1]), 4)
            except (ValueError, IndexError):
                level = 2
            parts.append(f"\n{'#' * level} {text}\n")
        elif style == "Title":
            parts.append(f"\n# {text}\n")
        else:
            parts.append(text)

    for table in document.tables:
        rendered = _table_to_text([[cell.text for cell in row.cells] for row in table.rows])
        if rendered:
            parts.append(f"\n[table]\n{rendered}\n")

    # DOCX has no reliable page boundaries without rendering it, so it becomes one
    # logical page; section headings still carry the locator information.
    return ParsedDocument(
        pages=[ParsedPage(page_number=None, text="\n".join(parts))],
        page_count=None,
    )


def _parse_text(path: Path) -> ParsedDocument:
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        text = path.read_text(encoding="utf-8", errors="replace")
        LOGGER.warning("%s is not valid UTF-8; undecodable bytes were replaced.", path.name)
    except OSError as exc:
        raise ParseError(f"Could not read {path.name}: {exc}") from exc

    return ParsedDocument(pages=[ParsedPage(page_number=None, text=text)], page_count=None)


def parse_document(path: Path) -> ParsedDocument:
    suffix = path.suffix.lower()

    if suffix not in SUPPORTED_EXTENSIONS:
        raise ParseError(f"Unsupported file type: {suffix}")

    if suffix == ".pdf":
        parsed = _parse_pdf(path)
    elif suffix == ".docx":
        parsed = _parse_docx(path)
    else:
        parsed = _parse_text(path)

    parsed.metadata.setdefault("source_format", suffix.lstrip("."))

    if parsed.is_empty:
        raise ParseError(
            f"No extractable text in {path.name}. If it is a scanned PDF it needs OCR, "
            "which this POC does not perform."
        )

    return parsed
