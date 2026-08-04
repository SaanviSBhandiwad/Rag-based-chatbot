"""The ingestion pipeline: discover -> parse -> chunk -> embed -> store.

Idempotent by design. Every file's SHA-256 is stored alongside it, so re-running
skips unchanged files and fully replaces changed ones. That means "run ingest
again" is always safe, which is the behaviour you want when someone drops a
corrected SOP into the folder.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path

from config import settings
from data_layer import repository
from data_layer.db import run_db
from data_layer.schema import ensure_schema, reset_corpus
from ingestion.chunker import chunk_document
from ingestion.parsers import SUPPORTED_EXTENSIONS, ParseError, parse_document
from llm_layer.embeddings import embed_texts

LOGGER = logging.getLogger(__name__)

# Folder name -> doc_type. Files placed directly in the documents root, or in any
# other subfolder, are typed "other".
KNOWN_DOC_TYPES = {"sop", "policy", "training_guide"}


@dataclass
class IngestResult:
    processed: int = 0
    skipped: int = 0
    chunks_written: int = 0
    errors: list[str] = field(default_factory=list)


def file_checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def infer_doc_type(path: Path, root: Path) -> str:
    try:
        relative = path.relative_to(root)
    except ValueError:
        return "other"

    if len(relative.parts) < 2:
        return "other"

    folder = relative.parts[0].lower()
    return folder if folder in KNOWN_DOC_TYPES else "other"


def discover_files(root: Path) -> list[Path]:
    if not root.exists():
        LOGGER.warning("Documents directory %s does not exist.", root)
        return []

    files = [
        p
        for p in sorted(root.rglob("*"))
        if p.is_file()
        and p.suffix.lower() in SUPPORTED_EXTENSIONS
        and not p.name.startswith(".")
        and "~$" not in p.name  # Word lock files
    ]
    return files


async def ingest_file(path: Path, root: Path, *, force: bool = False) -> tuple[int, bool]:
    """Ingest one file. Returns (chunks_written, was_skipped)."""
    source_path = str(path)
    checksum = await run_db(file_checksum, path)

    existing = await run_db(repository.get_document_by_path, source_path)
    if existing and existing["checksum"] == checksum and not force:
        LOGGER.info("Unchanged, skipping: %s", path.name)
        return 0, True

    doc_type = infer_doc_type(path, root)
    LOGGER.info("Parsing %s (type=%s)", path.name, doc_type)

    parsed = await run_db(parse_document, path)
    chunks = chunk_document(parsed, filename=path.name, doc_type=doc_type)

    if not chunks:
        raise ParseError(f"{path.name} parsed but produced no usable chunks.")

    LOGGER.info("Embedding %d chunk(s) from %s", len(chunks), path.name)
    vectors = await embed_texts([c.content for c in chunks])

    if len(vectors) != len(chunks):
        raise RuntimeError(
            f"Embedding count mismatch for {path.name}: "
            f"{len(vectors)} vectors for {len(chunks)} chunks."
        )

    document_id = await run_db(
        repository.upsert_document,
        filename=path.name,
        doc_type=doc_type,
        source_path=source_path,
        checksum=checksum,
        page_count=parsed.page_count,
        metadata={
            "chunk_size": settings.CHUNK_SIZE,
            "chunk_overlap": settings.CHUNK_OVERLAP,
            "embedding_model": settings.EMBEDDING_MODEL,
            **parsed.metadata,
        },
    )

    payload = [
        {
            "chunk_index": chunk.chunk_index,
            "content": chunk.content,
            "embedding": vector,
            "token_count": chunk.token_count,
            "page_number": chunk.page_number,
            "section": chunk.section,
            "metadata": chunk.metadata,
        }
        for chunk, vector in zip(chunks, vectors)
    ]

    written = await run_db(repository.insert_chunks, document_id, payload)
    await run_db(repository.set_chunk_count, document_id, written)

    LOGGER.info("Indexed %s: %d chunk(s)", path.name, written)
    return written, False


async def ingest_directory(
    root: Path | None = None,
    *,
    reset: bool = False,
    force: bool = False,
) -> IngestResult:
    root = Path(root or settings.DOCUMENTS_PATH)
    result = IngestResult()

    if reset:
        LOGGER.warning("--reset: dropping all indexed documents before ingesting.")
        await run_db(reset_corpus)
    else:
        await run_db(ensure_schema)

    files = discover_files(root)
    if not files:
        LOGGER.warning(
            "No supported documents found under %s. Supported types: %s",
            root,
            ", ".join(sorted(SUPPORTED_EXTENSIONS)),
        )
        return result

    LOGGER.info("Found %d candidate file(s) under %s", len(files), root)

    for path in files:
        try:
            written, was_skipped = await ingest_file(path, root, force=force or reset)
        except ParseError as exc:
            # A single unreadable file should not abort the whole run.
            LOGGER.error("Skipping %s: %s", path.name, exc)
            result.errors.append(f"{path.name}: {exc}")
            continue
        except Exception as exc:  # noqa: BLE001
            LOGGER.exception("Failed to ingest %s", path.name)
            result.errors.append(f"{path.name}: {exc}")
            continue

        if was_skipped:
            result.skipped += 1
        else:
            result.processed += 1
            result.chunks_written += written

    LOGGER.info(
        "Ingestion finished: %d processed, %d unchanged, %d chunk(s) written, %d error(s)",
        result.processed,
        result.skipped,
        result.chunks_written,
        len(result.errors),
    )
    return result
