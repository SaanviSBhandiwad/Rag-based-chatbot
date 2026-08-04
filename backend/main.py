"""FastAPI application entrypoint.

Starts the DB pool, applies the schema, compiles the agent graph, then serves the
API. Interactive docs at http://localhost:8000/docs
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from agentic.graph import get_graph
from api import chat, documents, health, sessions
from config import settings
from data_layer.db import close_pool, init_pool, run_db
from data_layer.schema import ensure_schema

LOGGER = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    LOGGER.info(
        "Starting %s knowledge assistant | chat=%s | embeddings=%s (dim %d)",
        settings.COMPANY_NAME,
        settings.LLM_MODEL,
        settings.EMBEDDING_MODEL,
        settings.EMBEDDING_DIM,
    )

    for warning in settings.warn_on_suspicious_config():
        LOGGER.warning("CONFIG: %s", warning)

    await run_db(init_pool)
    await run_db(ensure_schema)
    get_graph()  # fail fast on a graph wiring error rather than on first request

    LOGGER.info("Startup complete.")
    try:
        yield
    finally:
        await run_db(close_pool)
        LOGGER.info("Shutdown complete.")


app = FastAPI(
    title="Internal Knowledge Base Agent",
    description=(
        "Agentic RAG over company SOPs, policy manuals, and training guides. "
        "Answers are grounded in retrieved documents and always cited."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(chat.router)
app.include_router(sessions.router)
app.include_router(documents.router)


@app.get("/", include_in_schema=False)
async def root() -> dict:
    return {
        "service": "Internal Knowledge Base Agent",
        "docs": "/docs",
        "health": "/api/health",
    }
