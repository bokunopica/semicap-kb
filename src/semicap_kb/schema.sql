-- semicap-kb schema (schema_version = 1, dims = 1024)
-- dims: 1024
--
-- Idempotent: every statement is IF NOT EXISTS. No DROP, no TRUNCATE.
-- Apply with `semicap-kb db init`. If config.embedding.dims differs from
-- `-- dims:` above, db init refuses to run instead of silently mixing spaces.
--
-- Notes
--  * chunks.tsv uses the 'simple' dictionary: no Chinese segmentation. Chinese
--    queries are covered by the rewrite step (see docs/architecture.md).
--  * vector index is HNSW with cosine ops, matching `embedding <=> $1`.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS schema_version (
    version    int PRIMARY KEY,
    dims       int NOT NULL,
    applied_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS documents (
    id           text PRIMARY KEY,
    title        text,
    source       text,
    pages        int,
    content_hash text,
    meta         jsonb NOT NULL DEFAULT '{}'::jsonb,
    created_at   timestamptz NOT NULL DEFAULT now(),
    updated_at   timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    id           text PRIMARY KEY,
    doc_id       text NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page         int,
    section_path text,
    block_type   text NOT NULL DEFAULT 'text',   -- text | table | table_window | ocr_text
    seq          int NOT NULL DEFAULT 0,
    content      text NOT NULL,
    content_hash text,
    acl          text[] NOT NULL DEFAULT '{public}',
    meta         jsonb NOT NULL DEFAULT '{}'::jsonb,
    embedding    vector(1024) NOT NULL,
    tsv          tsvector GENERATED ALWAYS AS (to_tsvector('simple', content)) STORED
);

CREATE INDEX IF NOT EXISTS idx_chunks_emb ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS idx_chunks_tsv ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks (doc_id);

CREATE TABLE IF NOT EXISTS kg_entities (
    id        bigserial PRIMARY KEY,
    name      text UNIQUE NOT NULL,
    norm_name text,
    degree    int NOT NULL DEFAULT 0,
    embedding vector(1024)
);

CREATE TABLE IF NOT EXISTS kg_triples (
    id       bigserial PRIMARY KEY,
    head     text NOT NULL,
    rel      text NOT NULL,
    tail     text NOT NULL,
    doc      text,
    page     int,
    section  text,
    evidence text
);

CREATE INDEX IF NOT EXISTS idx_kg_head ON kg_triples (head);
CREATE INDEX IF NOT EXISTS idx_kg_tail ON kg_triples (tail);
