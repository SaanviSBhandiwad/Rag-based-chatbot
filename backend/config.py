"""Single source of truth for every tunable parameter.

Everything is read from environment variables (populated from `.env` by Docker
Compose) and validated at import time, so a misconfiguration fails fast and
loudly at startup rather than on the first user question.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, computed_field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LOGGER = logging.getLogger(__name__)

# Embedding dimensions we know about, used to catch EMBEDDING_DIM/model mismatches
# before they turn into an opaque pgvector insert error.
KNOWN_EMBEDDING_DIMS: dict[str, int] = {
    "gemini/text-embedding-004": 768,
    "gemini/gemini-embedding-001": 3072,
    "openai/text-embedding-3-small": 1536,
    "openai/text-embedding-3-large": 3072,
    "openai/text-embedding-ada-002": 1536,
    "all-MiniLM-L6-v2": 384,
    "sentence-transformers/all-MiniLM-L6-v2": 384,
    "all-mpnet-base-v2": 768,
    "voyage/voyage-3": 1024,
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ---------- General ----------
    COMPANY_NAME: str = "Meridian Logistics"
    FALLBACK_CONTACT: str = "your shift supervisor or the Ops Help Desk"
    SYSTEM_PROMPT_PATH: Path = Path("/app/config/system_prompt.md")
    LOG_LEVEL: str = "INFO"

    # ---------- LLM Layer ----------
    LLM_PROVIDER: Literal["gemini", "openai", "anthropic", "ollama"] = "gemini"
    LLM_MODEL: str = "gemini/gemini-2.5-flash"
    LLM_FAST_MODEL: str = ""
    LLM_TEMPERATURE: float = Field(default=0.1, ge=0.0, le=2.0)
    LLM_MAX_TOKENS: int = Field(default=1024, gt=0)
    LLM_TIMEOUT_SECONDS: int = Field(default=60, gt=0)

    GEMINI_API_KEY: str = ""
    OPENAI_API_KEY: str = ""
    ANTHROPIC_API_KEY: str = ""
    OLLAMA_API_BASE: str = "http://ollama:11434"

    # ---------- Embedding Layer ----------
    EMBEDDING_PROVIDER: Literal["gemini", "openai", "local"] = "gemini"
    EMBEDDING_MODEL: str = "gemini/text-embedding-004"
    EMBEDDING_DIM: int = Field(default=768, gt=0, le=16000)
    EMBEDDING_BATCH_SIZE: int = Field(default=32, gt=0, le=256)

    # ---------- Agentic Layer ----------
    RETRIEVAL_TOP_K: int = Field(default=5, gt=0, le=50)
    RETRIEVAL_CANDIDATE_K: int = Field(default=20, gt=0, le=200)
    MAX_RETRIEVAL_RETRIES: int = Field(default=2, ge=0, le=5)
    RELEVANCE_GRADING_ENABLED: bool = True
    HYBRID_SEARCH_ENABLED: bool = False
    INTENT_CLASSIFICATION_ENABLED: bool = True
    SIMILARITY_THRESHOLD: float = Field(default=0.25, ge=0.0, le=1.0)
    CONVERSATION_HISTORY_TURNS: int = Field(default=6, ge=0, le=50)

    # ---------- Ingestion ----------
    CHUNK_SIZE: int = Field(default=1000, gt=50, le=8000)
    CHUNK_OVERLAP: int = Field(default=150, ge=0)
    DOCUMENTS_PATH: Path = Path("/app/data/documents")

    # ---------- Data Layer ----------
    POSTGRES_HOST: str = "db"
    POSTGRES_PORT: int = 5432
    POSTGRES_DB: str = "knowledge_base"
    POSTGRES_USER: str = "kb_admin"
    POSTGRES_PASSWORD: str = "changeme_in_env_only"

    # ---------- Backend ----------
    BACKEND_PORT: int = 8000
    CORS_ORIGINS: str = "http://localhost:8501"

    # --- validators ---

    @field_validator("CHUNK_OVERLAP")
    @classmethod
    def _overlap_below_size(cls, v: int, info) -> int:
        size = info.data.get("CHUNK_SIZE")
        if size is not None and v >= size:
            raise ValueError(
                f"CHUNK_OVERLAP ({v}) must be smaller than CHUNK_SIZE ({size}); "
                "otherwise chunking never advances through the document."
            )
        return v

    # --- derived values ---

    @computed_field  # type: ignore[prop-decorator]
    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def fast_model(self) -> str:
        """Model used for the cheap internal agent steps."""
        return self.LLM_FAST_MODEL.strip() or self.LLM_MODEL

    @computed_field  # type: ignore[prop-decorator]
    @property
    def postgres_dsn(self) -> str:
        return (
            f"postgresql://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}"
            f"@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
        )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def active_api_key(self) -> str:
        return {
            "gemini": self.GEMINI_API_KEY,
            "openai": self.OPENAI_API_KEY,
            "anthropic": self.ANTHROPIC_API_KEY,
            "ollama": "not-required",
        }[self.LLM_PROVIDER]

    def public_config(self) -> dict:
        """Non-secret config, safe to expose to the frontend via /api/config."""
        return {
            "company_name": self.COMPANY_NAME,
            "fallback_contact": self.FALLBACK_CONTACT,
            "llm_provider": self.LLM_PROVIDER,
            "llm_model": self.LLM_MODEL,
            "llm_fast_model": self.fast_model,
            "llm_temperature": self.LLM_TEMPERATURE,
            "llm_max_tokens": self.LLM_MAX_TOKENS,
            "embedding_provider": self.EMBEDDING_PROVIDER,
            "embedding_model": self.EMBEDDING_MODEL,
            "embedding_dim": self.EMBEDDING_DIM,
            "retrieval_top_k": self.RETRIEVAL_TOP_K,
            "max_retrieval_retries": self.MAX_RETRIEVAL_RETRIES,
            "relevance_grading_enabled": self.RELEVANCE_GRADING_ENABLED,
            "hybrid_search_enabled": self.HYBRID_SEARCH_ENABLED,
            "intent_classification_enabled": self.INTENT_CLASSIFICATION_ENABLED,
            "chunk_size": self.CHUNK_SIZE,
            "chunk_overlap": self.CHUNK_OVERLAP,
            "api_key_configured": bool(self.active_api_key),
        }

    def warn_on_suspicious_config(self) -> list[str]:
        """Non-fatal configuration warnings, surfaced in logs and /api/health."""
        warnings: list[str] = []

        expected = KNOWN_EMBEDDING_DIMS.get(self.EMBEDDING_MODEL)
        if expected is not None and expected != self.EMBEDDING_DIM:
            warnings.append(
                f"EMBEDDING_DIM={self.EMBEDDING_DIM} but {self.EMBEDDING_MODEL} "
                f"produces {expected}-dimensional vectors. Set EMBEDDING_DIM={expected}."
            )

        if self.LLM_PROVIDER != "ollama" and not self.active_api_key:
            warnings.append(
                f"LLM_PROVIDER={self.LLM_PROVIDER} but no matching API key is set. "
                "Chat requests will fail until you add one to .env."
            )

        if self.EMBEDDING_PROVIDER == "gemini" and not self.GEMINI_API_KEY:
            warnings.append(
                "EMBEDDING_PROVIDER=gemini but GEMINI_API_KEY is empty. "
                "Ingestion and retrieval will fail."
            )

        if self.POSTGRES_PASSWORD == "changeme_in_env_only":
            warnings.append("POSTGRES_PASSWORD is still the example default.")

        return warnings


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()

logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
)
