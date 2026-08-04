"""Health and config endpoints."""

from __future__ import annotations

import logging

from fastapi import APIRouter

from api.schemas import ComponentHealth, HealthResponse
from config import settings
from data_layer import vector_search
from data_layer.db import fetch_one, run_db
from llm_layer import embeddings as embedding_layer
from llm_layer import router as llm_router

LOGGER = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["system"])


@router.get("/health/live")
async def live() -> dict:
    """Liveness only — no external calls, safe for the container health check."""
    return {"status": "alive"}


@router.get("/health", response_model=HealthResponse)
async def health(deep: bool = False) -> HealthResponse:
    """Readiness check.

    `deep=true` additionally makes one real call to the LLM and embedding providers,
    which costs a few tokens — useful when diagnosing a bad API key.
    """
    # --- database ---
    try:
        await run_db(fetch_one, "SELECT 1 AS ok")
        db = ComponentHealth(ok=True)
    except Exception as exc:  # noqa: BLE001
        db = ComponentHealth(ok=False, detail=str(exc))

    # --- corpus ---
    corpus: dict = {}
    if db.ok:
        try:
            corpus = await run_db(vector_search.corpus_stats)
        except Exception as exc:  # noqa: BLE001
            corpus = {"error": str(exc)}

    # --- providers ---
    if deep:
        llm_status = await llm_router.health_check()
        llm = ComponentHealth(
            ok=llm_status["reachable"],
            detail=llm_status["error"],
            info={"model": llm_status["model"]},
        )

        emb_status = await embedding_layer.health_check()
        emb = ComponentHealth(
            ok=emb_status["reachable"],
            detail=emb_status["error"],
            info={"model": emb_status["model"], "dim": emb_status.get("dim")},
        )
    else:
        key_ok = settings.LLM_PROVIDER == "ollama" or bool(settings.active_api_key)
        llm = ComponentHealth(
            ok=key_ok,
            detail=None if key_ok else "No API key configured for the selected provider.",
            info={"model": settings.LLM_MODEL, "checked": "config only"},
        )
        emb = ComponentHealth(
            ok=True,
            detail=None,
            info={"model": settings.EMBEDDING_MODEL, "checked": "config only"},
        )

    warnings = settings.warn_on_suspicious_config()
    if corpus.get("document_count") == 0:
        warnings.append(
            "No documents are indexed yet. Add files under data/documents/ and run: "
            "docker compose --profile ingest run --rm ingest"
        )

    all_ok = db.ok and llm.ok and emb.ok
    return HealthResponse(
        status="ok" if all_ok else "degraded",
        database=db,
        llm=llm,
        embeddings=emb,
        corpus=corpus,
        warnings=warnings,
    )


@router.get("/config")
async def get_config() -> dict:
    """Non-secret runtime config, so the UI can show which model answered."""
    return settings.public_config()
