"""Document inventory, upload, and ingestion trigger."""

from __future__ import annotations

import asyncio
import logging
import re
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from api.schemas import DocumentOut, IngestResponse
from config import settings
from data_layer import repository, vector_search
from data_layer.db import run_db
from ingestion.parsers import SUPPORTED_EXTENSIONS
from ingestion.pipeline import ingest_directory

LOGGER = logging.getLogger(__name__)

router = APIRouter(prefix="/api/documents", tags=["documents"])

DOC_TYPES = {"sop", "policy", "training_guide", "other"}
MAX_UPLOAD_BYTES = 50 * 1024 * 1024

# Ingestion rewrites whole documents; two concurrent runs over the same folder would
# race on the same rows, so serialize them.
_ingest_lock = asyncio.Lock()

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._ \-()]")


def _safe_filename(name: str) -> str:
    """Strip any path components and unusual characters from an uploaded name."""
    base = Path(name).name
    cleaned = _SAFE_NAME_RE.sub("_", base).strip()
    if not cleaned or cleaned.startswith("."):
        raise HTTPException(status_code=400, detail=f"Unusable filename: {name!r}")
    return cleaned


@router.get("", response_model=list[DocumentOut])
async def list_documents() -> list[DocumentOut]:
    rows = await run_db(repository.list_documents)
    return [DocumentOut(**row) for row in rows]


@router.get("/stats")
async def corpus_stats() -> dict:
    return await run_db(vector_search.corpus_stats)


@router.post("/ingest", response_model=IngestResponse)
async def trigger_ingest(reset: bool = False) -> IngestResponse:
    if _ingest_lock.locked():
        raise HTTPException(status_code=409, detail="An ingestion run is already in progress.")

    async with _ingest_lock:
        try:
            result = await ingest_directory(reset=reset)
        except Exception as exc:  # noqa: BLE001
            LOGGER.exception("Ingestion failed")
            raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc

    return IngestResponse(
        status="completed" if not result.errors else "completed_with_errors",
        documents_processed=result.processed,
        documents_skipped=result.skipped,
        chunks_written=result.chunks_written,
        errors=result.errors,
    )


@router.post("/upload", status_code=201)
async def upload_document(
    file: UploadFile = File(...),
    doc_type: str = Form("sop"),
) -> dict:
    """Save a file into the ingestion folder. Does not ingest it — call /ingest after."""
    if doc_type not in DOC_TYPES:
        raise HTTPException(
            status_code=400, detail=f"doc_type must be one of {sorted(DOC_TYPES)}"
        )

    filename = _safe_filename(file.filename or "")
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type {suffix!r}. Supported: {sorted(SUPPORTED_EXTENSIONS)}",
        )

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)}MB limit.",
        )

    target_dir = Path(settings.DOCUMENTS_PATH) / doc_type
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / filename

    await asyncio.to_thread(target.write_bytes, content)
    LOGGER.info("Stored upload at %s (%d bytes)", target, len(content))

    return {
        "status": "stored",
        "filename": filename,
        "doc_type": doc_type,
        "path": str(target),
        "bytes": len(content),
        "next_step": "POST /api/documents/ingest to index it",
    }


@router.delete("/{document_id}", status_code=204)
async def delete_document(document_id: str) -> None:
    """Remove a document and its chunks from the index.

    The source file stays on disk, so a later ingestion run will re-index it.
    """
    deleted = await run_db(repository.delete_document, document_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found")
