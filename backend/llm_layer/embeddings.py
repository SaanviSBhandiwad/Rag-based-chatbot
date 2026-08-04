"""Embedding generation, independent of the chat provider.

Chat model and embedding model are configured separately on purpose: they are
different services with different dimensions and costs, and switching one should
not force switching the other. Note that changing the embedding model *does*
require re-ingesting the corpus — vectors from different models are not
comparable.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import litellm
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from config import settings
from llm_layer.router import _AUTH_ERRORS, _TRANSIENT, LLMError, _configure_litellm

LOGGER = logging.getLogger(__name__)

_configure_litellm()

_local_model: Any = None
_dim_verified = False


class EmbeddingError(RuntimeError):
    pass


# --------------------------------------------------------------------------- #
# Local (offline) provider
# --------------------------------------------------------------------------- #

def _load_local_model() -> Any:
    """Lazily load sentence-transformers.

    Kept out of the default image because it pulls in torch (~2GB). Build with
    INSTALL_LOCAL_EMBEDDINGS=true to enable EMBEDDING_PROVIDER=local.
    """
    global _local_model
    if _local_model is not None:
        return _local_model

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise EmbeddingError(
            "EMBEDDING_PROVIDER=local requires sentence-transformers, which is not "
            "installed in this image. Rebuild with:\n"
            "  docker compose build --build-arg INSTALL_LOCAL_EMBEDDINGS=true backend ingest\n"
            "or switch to EMBEDDING_PROVIDER=gemini in .env."
        ) from exc

    model_name = settings.EMBEDDING_MODEL
    # Strip any provider prefix left over from a copy-pasted .env value.
    if "/" in model_name and model_name.split("/", 1)[0] in {"gemini", "openai", "local"}:
        model_name = model_name.split("/", 1)[1]

    # Weights land in HF_HOME (/app/.cache), which compose mounts as a named
    # volume so the download survives container restarts.
    LOGGER.info("Loading local embedding model %s", model_name)
    _local_model = SentenceTransformer(model_name)
    return _local_model


def _embed_local_sync(texts: list[str]) -> list[list[float]]:
    model = _load_local_model()
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return [list(map(float, v)) for v in vectors]


# --------------------------------------------------------------------------- #
# API providers (via LiteLLM)
# --------------------------------------------------------------------------- #

@retry(
    retry=retry_if_exception_type(_TRANSIENT),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    reraise=True,
)
async def _aembedding(**kwargs: Any):
    return await litellm.aembedding(**kwargs)


async def _embed_api(texts: list[str]) -> list[list[float]]:
    model = settings.EMBEDDING_MODEL
    if "/" not in model:
        model = f"{settings.EMBEDDING_PROVIDER}/{model}"

    try:
        response = await _aembedding(model=model, input=texts)
        return [item["embedding"] for item in response["data"]]
    except _AUTH_ERRORS as exc:
        raise EmbeddingError(
            f"Authentication failed for embedding model {model}. Check the API key in .env."
        ) from exc
    except Exception as exc:  # noqa: BLE001
        # Some embedding endpoints only accept a single input per call. Retry
        # one-at-a-time before giving up so a batching quirk isn't fatal.
        if len(texts) > 1:
            LOGGER.warning(
                "Batch embedding failed for %s (%s); falling back to per-item calls.",
                model,
                exc,
            )
            out: list[list[float]] = []
            for text in texts:
                single = await _aembedding(model=model, input=[text])
                out.append(single["data"][0]["embedding"])
            return out
        raise EmbeddingError(f"Embedding call to {model} failed: {exc}") from exc


# --------------------------------------------------------------------------- #
# Public interface
# --------------------------------------------------------------------------- #

def _verify_dim(vectors: list[list[float]]) -> None:
    """Fail loudly the first time a model returns an unexpected dimension."""
    global _dim_verified
    if _dim_verified or not vectors:
        return

    actual = len(vectors[0])
    if actual != settings.EMBEDDING_DIM:
        raise EmbeddingError(
            f"{settings.EMBEDDING_MODEL} returned {actual}-dimensional vectors but "
            f"EMBEDDING_DIM={settings.EMBEDDING_DIM}.\n"
            f"Set EMBEDDING_DIM={actual} in .env, then wipe and re-ingest:\n"
            "  docker compose --profile ingest run --rm ingest --reset"
        )
    _dim_verified = True


async def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a list of documents, batched per EMBEDDING_BATCH_SIZE."""
    if not texts:
        return []

    batch_size = settings.EMBEDDING_BATCH_SIZE
    vectors: list[list[float]] = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        if settings.EMBEDDING_PROVIDER == "local":
            batch_vectors = await asyncio.to_thread(_embed_local_sync, batch)
        else:
            batch_vectors = await _embed_api(batch)
        vectors.extend(batch_vectors)

    _verify_dim(vectors)
    return vectors


async def embed_query(text: str) -> list[float]:
    """Embed a single search query."""
    vectors = await embed_texts([text])
    if not vectors:
        raise EmbeddingError("Embedding provider returned no vector for the query.")
    return vectors[0]


async def health_check() -> dict[str, Any]:
    model = settings.EMBEDDING_MODEL
    if settings.EMBEDDING_PROVIDER == "gemini" and not settings.GEMINI_API_KEY:
        return {"reachable": False, "model": model, "error": "GEMINI_API_KEY not set"}
    if settings.EMBEDDING_PROVIDER == "openai" and not settings.OPENAI_API_KEY:
        return {"reachable": False, "model": model, "error": "OPENAI_API_KEY not set"}

    try:
        vector = await embed_query("health check")
        return {"reachable": True, "model": model, "dim": len(vector), "error": None}
    except (EmbeddingError, LLMError) as exc:
        return {"reachable": False, "model": model, "error": str(exc)}
    except Exception as exc:  # noqa: BLE001
        return {"reachable": False, "model": model, "error": str(exc)}
