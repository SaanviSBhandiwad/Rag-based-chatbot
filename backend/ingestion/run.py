"""CLI entrypoint for the ingestion worker.

    docker compose --profile ingest run --rm ingest
    docker compose --profile ingest run --rm ingest --reset
    docker compose --profile ingest run --rm ingest --path /app/data/documents/sop
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

from config import settings
from data_layer.db import close_pool, init_pool, run_db
from ingestion.pipeline import ingest_directory

LOGGER = logging.getLogger("ingestion")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="ingest",
        description="Parse, chunk, embed and index documents into Postgres/pgvector.",
    )
    parser.add_argument(
        "--path",
        type=Path,
        default=None,
        help=f"Directory to ingest (default: {settings.DOCUMENTS_PATH})",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Drop all indexed documents first. Use after changing the embedding model.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-index every file even if its checksum is unchanged.",
    )
    return parser.parse_args(argv)


async def main_async(args: argparse.Namespace) -> int:
    for warning in settings.warn_on_suspicious_config():
        LOGGER.warning("CONFIG: %s", warning)

    await run_db(init_pool)
    try:
        result = await ingest_directory(args.path, reset=args.reset, force=args.force)
    finally:
        await run_db(close_pool)

    print()
    print("=" * 62)
    print(f"  documents indexed   : {result.processed}")
    print(f"  unchanged (skipped) : {result.skipped}")
    print(f"  chunks written      : {result.chunks_written}")
    print(f"  embedding model     : {settings.EMBEDDING_MODEL} (dim {settings.EMBEDDING_DIM})")
    if result.errors:
        print(f"  errors              : {len(result.errors)}")
        for error in result.errors:
            print(f"      - {error}")
    print("=" * 62)

    if result.processed == 0 and result.skipped == 0:
        print(
            "\nNothing was indexed. Put .pdf/.docx/.txt/.md files under\n"
            "  data/documents/sop/, data/documents/policy/, or data/documents/training_guide/\n"
            "and run this again."
        )

    # Non-zero only if every file failed — partial success is still success.
    return 1 if result.errors and result.processed == 0 else 0


def main() -> None:
    args = parse_args()
    try:
        sys.exit(asyncio.run(main_async(args)))
    except KeyboardInterrupt:
        print("\nInterrupted.")
        sys.exit(130)


if __name__ == "__main__":
    main()
