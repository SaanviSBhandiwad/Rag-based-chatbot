"""Postgres connection pool.

Deliberately plain psycopg3 + raw SQL rather than an ORM: the interesting queries
here are vector-similarity and full-text-rank queries that an ORM would only
obscure, and it keeps the dependency surface small for a POC.

The pool is synchronous. Async callers (FastAPI handlers, LangGraph nodes) go
through `run_db()`, which hands the blocking call to a worker thread so the event
loop is never blocked.
"""

from __future__ import annotations

import asyncio
import logging
import time
from contextlib import contextmanager
from typing import Any, Callable, Iterator, TypeVar

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from config import settings

LOGGER = logging.getLogger(__name__)

T = TypeVar("T")

_pool: ConnectionPool | None = None


def init_pool(retries: int = 10, delay: float = 2.0) -> ConnectionPool:
    """Open the pool, waiting for Postgres to accept connections.

    Compose health checks usually make this unnecessary, but the ingestion worker
    and a cold `docker compose up` can still race the database's first startup.
    """
    global _pool
    if _pool is not None:
        return _pool

    pool = ConnectionPool(
        conninfo=settings.postgres_dsn,
        min_size=1,
        max_size=10,
        kwargs={"row_factory": dict_row},
        open=False,
    )

    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            pool.open(wait=True, timeout=10)
            with pool.connection() as conn:
                conn.execute("SELECT 1")
            LOGGER.info("Connected to Postgres at %s:%s", settings.POSTGRES_HOST, settings.POSTGRES_PORT)
            _pool = pool
            return pool
        except Exception as exc:  # noqa: BLE001 - want to retry on any connection failure
            last_error = exc
            LOGGER.warning("Postgres not ready (attempt %d/%d): %s", attempt, retries, exc)
            time.sleep(delay)

    raise RuntimeError(f"Could not connect to Postgres after {retries} attempts") from last_error


def close_pool() -> None:
    global _pool
    if _pool is not None:
        _pool.close()
        _pool = None


def get_pool() -> ConnectionPool:
    if _pool is None:
        return init_pool()
    return _pool


@contextmanager
def connection() -> Iterator[psycopg.Connection]:
    """Transactional connection from the pool (commits on clean exit)."""
    with get_pool().connection() as conn:
        yield conn


def fetch_all(sql: str, params: tuple | dict | None = None) -> list[dict[str, Any]]:
    with connection() as conn:
        cur = conn.execute(sql, params)
        return cur.fetchall()


def fetch_one(sql: str, params: tuple | dict | None = None) -> dict[str, Any] | None:
    with connection() as conn:
        cur = conn.execute(sql, params)
        return cur.fetchone()


def execute(sql: str, params: tuple | dict | None = None) -> int:
    with connection() as conn:
        cur = conn.execute(sql, params)
        return cur.rowcount


async def run_db(fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    """Run a blocking DB helper on a worker thread."""
    return await asyncio.to_thread(fn, *args, **kwargs)


def to_vector_literal(vector: list[float]) -> str:
    """pgvector accepts its text representation: '[0.1,0.2,...]'."""
    return "[" + ",".join(f"{v:.8f}" for v in vector) + "]"
