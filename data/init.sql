-- Runs once, on first creation of the Postgres data volume.
--
-- Only the extensions live here. All table DDL is applied idempotently by the
-- application at startup (backend/data_layer/schema.py) because the embedding
-- column's dimension depends on EMBEDDING_DIM in .env — it cannot be a
-- hardcoded constant in a static SQL file.

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;   -- gen_random_uuid()
CREATE EXTENSION IF NOT EXISTS pg_trgm;    -- fuzzy/keyword matching for hybrid search
