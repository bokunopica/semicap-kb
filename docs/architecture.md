# Architecture

## 1. Components

| Module | Responsibility |
|---|---|
| `config.py` | pydantic-settings config: `config.yaml` + `.env` + `SEMICAP_KB__*` env overrides; `${VAR}` expansion; secret masking for `config show` |
| `db.py` | psycopg pool + pgvector adapter, idempotent schema init, `schema_version` / dims guards, row helpers (`upsert_document`, `insert_chunks`, …) |
| `ingest/` | `pp_json_to_md` (parse artifacts → page-marked md), `chunk` (5 rules), `pipeline` (chunk → embed → upsert) |
| `providers/` | `embedding` (`/v1/embeddings`), `rerank` (`/v1/rerank`, raw logits), `llm` (`/v1/chat/completions`) — all OpenAI-compatible HTTP, retried |
| `retrieval/` | `dense` (HNSW cosine), `keyword` (PG FTS), `kg` (entity linking + neighborhood), `fusion` (weighted RRF), `rerank` (sigmoid + threshold), `rewrite` (en/exp routing), `search` (orchestration for one query), `types` (`Hit`) |
| `graph/` | `state` (TypedDict), `nodes` (route/rewrite/dense/keyword/kg/rrf_fuse/rerank/filter/generate/validate/refuse), `build` (graph + checkpointer), `run` (`ask` + CLI) |
| `mcp_server.py` | MCP tools over the same functions |
| `kg/import_kg.py` | triples json → `kg_entities` / `kg_triples` |

## 2. Storage

`schema.sql` (`schema_version = 1`, `dims = 1024`):

- `schema_version(version, dims, applied_at)` — exactly one row
- `documents(id, title, source, pages, content_hash, meta, created_at, updated_at)`
- `chunks(id, doc_id, page, section_path, block_type, seq, content, content_hash, acl[], meta, embedding vector(1024), tsv generated)`
- `kg_entities(id, name unique, norm_name, degree, embedding vector(1024))`
- `kg_triples(id, head, rel, tail, doc, page, section, evidence)`
- Indexes: `idx_chunks_emb` (HNSW, `vector_cosine_ops`), `idx_chunks_tsv` (GIN), `idx_chunks_doc` (btree), `idx_kg_head` / `idx_kg_tail` (btree)

`chunk_id = {doc}:p{page}:{seq:03d}` (seq per document), `content_hash = sha256(normalised content)[:16]`.

### Schema evolution policy

- `db init` is explicit, idempotent, **never drops or truncates**.
- Stored `version` != build's `SCHEMA_VERSION` → hard error, no automatic migration.
- `config.embedding.dims` != schema's declared dims → `db init` refuses to run; a DB initialised with different dims is refused at connect time too.
- `docker compose` mounts `schema.sql` into `/docker-entrypoint-initdb.d/` — that only runs on a **fresh volume**. The volume is the database; deleting it destroys data.
- Optional LangGraph checkpointer tables (`checkpoints`, `checkpoint_blobs`, `checkpoint_writes`, `checkpoint_migrations`) are created by `PostgresSaver.setup()` only when `checkpoint.enabled: true`.

On this machine's tiny corpus (851 rows) PostgreSQL's planner prefers a sequential scan; the indexes are used once the table grows. Verified with `SET enable_seqscan = off`:

```
-- dense
Index Scan using idx_chunks_emb on chunks   Order By: (embedding <=> $1)
-- keyword
Bitmap Index Scan on idx_chunks_tsv          Index Cond: (tsv @@ query)
```

## 3. Chunking (CPU, rules only)

1. Split on `<!-- page N -->` — a chunk never crosses a page boundary, so `page` is trustworthy.
2. Heading stack (`#`…`######`) → `section_path`; no heading → `(未识别章节)`.
3. Paragraphs are packed up to `chunk.max_chars` (600); a heading or a page break flushes the buffer; an over-long paragraph is split at sentence ends.
4. An HTML `<table>` becomes one chunk (`block_type=table`); with more data rows than `chunk.table_rows_per_window` (12) it is cut into windows that each **repeat the header row(s)** (`block_type=table_window`).
5. Identical content (same hash) inside one document is kept once.

`ingest` replaces a document by deleting its chunks and re-inserting (only that document, inside one transaction).

## 4. Retrieval

```
dense    : SELECT ... ORDER BY embedding <=> $q LIMIT k            (cosine, HNSW)
keyword  : to_tsquery('simple', 't1 | t2 | ...'), ORDER BY ts_rank_cd(tsv, q)
kg       : link entities -> 1+1 hop neighborhood (<= kg.max_triples) -> text block
fusion   : score = Σ_routes w_route / (rrf_k + rank), rrf_k = 60, weights dense/keyword/kg
rerank   : top `rerank.candidates` (64) -> /v1/rerank -> sigmoid(logit) -> >= threshold -> top_k
```

Notes that matter:

- **Keyword route ORs the tokens.** `websearch_to_tsquery` ANDs them, which returns nothing as soon as one token is missing — constant with mixed Chinese/English rewrite output. `ts_rank_cd` ranks documents that match more tokens higher.
- **No Chinese segmentation.** `simple` dictionary; a CJK run is a single token, so a purely Chinese question matches almost nothing on this route. Recall comes from the rewrite step; with `rewrite.mode: off` this route degenerates and dense carries the answer.
- **Rerank returns raw logits** (e.g. +10.6 / −9.9), not a 0–1 similarity. `sigmoid(logit) >= rerank.threshold` is the only threshold in the pipeline; 0.2 is a default to re-scan on your own corpus.

### KG route

- Linking (`kg.link_mode`): `rule` = alarm-code regex `\bE(0[1-9]|1[0-6])\b` + entity-name containment (names ≥ 10 chars, degree ≤ 3); `vector` = entity-name vectors only (top-3, `kg.entity_sim_threshold`); `both` = rule + vector.
- Neighborhood: breadth-first from each linked entity, 1 hop then 1 more, ≤ `kg.max_triples` (14) triples, entities with degree > 25 never expanded.
- `kg.require_code: true` injects a neighborhood only when the entity is adjacent to an alarm code — otherwise generic entities ("equipment", "bath temperature") drag in unrelated triples.
- Render: `{h} —REL(中文)→ {t}  [doc p.page] 证据: {ev[:120]}` under a header line `实体 X 的 KG 邻域：`.
- Entity embeddings are recomputed from entity names at import time (never mapped by row order of an external vector file).

## 5. Rewrite routing

The offline experiment produced `en` / `exp` variants per question type. At serving time the type is unknown, so a rule stands in:

- alarm code (`E01`–`E16`) or an equipment model token (`UO1200`, `QZ-…`, `PCT6000`, `XX-1234`) → `exp`
- otherwise → `en`

`rewrite.mode: auto | off | en | exp | both`. LLM failure falls back to the original question (never an error).

`exp` prompt: keep Chinese, append English terms in parentheses after key nouns.
`en` prompt: translate to English, keep codes / model numbers / units verbatim.

## 6. Graph

```
route → rewrite → [dense ∥ keyword ∥ kg] → rrf_fuse → rerank → filter
      → (contexts empty → refuse) → generate → validate
      → (valid → END | attempts<2 → generate | else → refuse)
```

- `mode: simple` skips rewrite / fusion / rerank: `route → dense → generate`.
- `generate` uses the v2 system prompt (Chinese, citation IDs `[ID:n]`, refusal sentence). Knowledge is rendered as
  `[ID:n] (doc p.page · section)\n<content>` and for KG blocks `[ID:n] (KG · KG 邻域: E01)\n…`.
- `validate` fails on an empty answer or an out-of-range `[ID:n]`. A refusal string from the model passes as a refusal.
  One retry is allowed (`attempts < 2`); after that → `refuse`.
- Refusal text is always exactly `手册里没有找到相关内容。`; `citations` is empty when refused.
- Every node appends a record to `state["trace"]` (counts, scores, attempt numbers) — this is what you look at when
  LangSmith tracing is on.
- Checkpointer: `MemorySaver` by default; `checkpoint.enabled: true` switches to `langgraph-checkpoint-postgres`
  (its own `setup()` is `IF NOT EXISTS`). Each `ask()` uses a fresh `thread_id` unless one is passed.

## 7. Observability

No evaluation code ships here. To inspect a run, turn on LangSmith tracing either through the
`tracing` config section (`langsmith: true`, `project`, `api_key`, `endpoint`) or with the three
environment variables, then read the graph trace:

```bash
export LANGCHAIN_TRACING_V2=true
export LANGCHAIN_API_KEY=...
export LANGCHAIN_PROJECT=semicap-kb
```

The graph nodes are traced by LangGraph itself; `llm.chat`, `embed` and `rerank.score` are wrapped
with `langsmith.traceable`, so the trace has one child run per model call.

## 8. Known limits

- Text-only: content that exists solely inside figures is not retrievable (images are referenced, not OCR'd).
- One corpus shape (page-marked md + HTML tables) is supported; other layouts need a different parser upstream.
- Small-corpus project: 3 manuals, ~274 pages in a private corpus; nothing here is a claim about generalisation.
- Tuning knobs (`rerank.threshold`, route weights, `kg.require_code`) were chosen on that private corpus and should be
  re-checked on yours.
