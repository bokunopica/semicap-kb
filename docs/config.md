# Configuration

`semicap-kb` reads one YAML file plus environment overrides. Precedence, highest first:

1. constructor kwargs (library use)
2. environment variables `SEMICAP_KB__<SECTION>__<KEY>[__<SUBKEY>]`
3. `.env` next to the config file (or in the working directory)
4. `config.yaml` — searched as `$SEMICAP_KB_CONFIG`, `./config.yaml`, `./config.example.yaml`, `~/.config/semicap-kb/config.yaml`

`${VAR}` inside a YAML value is expanded from the process environment (`.env` fills gaps; unset → empty string).
Env var names are case-insensitive: `SEMICAP_KB__LLM__MODEL=...` and `semicap_kb__llm__model=...` are the same.

`semicap-kb config show [--json]` prints the effective config with `api_key` and the DSN password masked
(`sk-***90`, `postgresql://postgres:***@host/db`).

## Sections

### database

| key | default | notes |
|---|---|---|
| `dsn` | `postgresql://postgres:***@127.0.0.1:5432/semicap_kb` | put the real password in `.env` or the env override, not in git |

### llm

| key | default | notes |
|---|---|---|
| `base_url` | `https://api.deepseek.com/v1` | any OpenAI-compatible chat endpoint |
| `model` | `deepseek-v4-flash` | |
| `api_key` | `${LLM_API_KEY}` | never commit it |
| `temperature` | `0.0` | rewrite and answering both run cold |
| `max_tokens` | `1200` | **reasoning models need headroom** — too small and `content` comes back empty |
| `reasoning_effort` | `low` | set to `""` for providers that reject the field |
| `timeout_s` | `120` | |

### embedding

| key | default | notes |
|---|---|---|
| `base_url` | `http://127.0.0.1:18812/v1` | `/v1/embeddings` |
| `model` | `Qwen/Qwen3-Embedding-0.6B` | |
| `dims` | `1024` | must match `schema.sql`; mismatch is a hard error |
| `api_key` | `""` | OpenAI-style endpoints need one |
| `batch_size` | `32` | |

### rerank

| key | default | notes |
|---|---|---|
| `enabled` | `true` | `false` → RRF order with no threshold |
| `base_url` | `http://127.0.0.1:18812/v1` | `/v1/rerank` |
| `model` | `Qwen3-Reranker-0.6B` | |
| `api_key` | `""` | |
| `candidates` | `64` | how many fused hits get scored |
| `threshold` | `0.2` | **sigmoid space** (raw logits are squashed first); re-scan on your corpus |

### retrieval

| key | default | notes |
|---|---|---|
| `top_k` | `5` | final contexts |
| `rrf_k` | `60` | `score = Σ w/(k + rank)` |
| `dense_weight` | `1.0` | |
| `keyword_weight` | `0.5` | |
| `kg_weight` | `0.5` | |
| `dense_min_sim` | `0.0` | cosine floor before fusion |

### kg

| key | default | notes |
|---|---|---|
| `enabled` | `true` | `false` → KG route returns nothing |
| `max_triples` | `14` | per linked entity |
| `link_mode` | `rule` | `rule` (code regex + name containment), `vector` (entity-name vectors), `both` |
| `entity_sim_threshold` | `0.72` | only used by `vector` / `both` |
| `require_code` | `true` | only inject neighborhoods adjacent to an alarm code |

### rewrite

| key | default | notes |
|---|---|---|
| `mode` | `auto` | `auto` (rule-based en/exp) / `off` / `en` / `exp` / `both` |

### chunk

| key | default | notes |
|---|---|---|
| `max_chars` | `600` | paragraph packing target |
| `table_rows_per_window` | `12` | larger tables become `table_window` chunks with the header repeated |

### checkpoint

| key | default | notes |
|---|---|---|
| `enabled` | `false` | `true` → `langgraph-checkpoint-postgres` (`setup()` runs `IF NOT EXISTS` DDL) |

### tracing

| key | default | notes |
|---|---|---|
| `langsmith` | `false` | `true` → LangGraph / LangChain tracing is switched on |
| `project` | `semicap-kb` | LangSmith project name |
| `api_key` | `${LANGSMITH_API_KEY}` | put the key in `.env`, not in git |
| `endpoint` | `https://api.smith.langchain.com` | point at a self-hosted/compatible collector if you have one |

With `tracing.langsmith: true` the app exports `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`,
`LANGSMITH_PROJECT`, `LANGSMITH_ENDPOINT` (plus the legacy `LANGCHAIN_*` twins) before
invoking the graph; the graph nodes, `llm.chat`, `embed` and `rerank.score` calls then
show up as runs in the trace. If any tracing variable is already set in the process
environment, the environment wins (so `LANGSMITH_TRACING=false` mutes a config that
has it on).

### mcp

| key | default | notes |
|---|---|---|
| `transport` | `stdio` | `stdio` / `http` |
| `host` | `127.0.0.1` | |
| `port` | `8766` | HTTP endpoint is `http://host:port/mcp` |
| `allow_ingest` | `false` | when `true`, `kb_ingest` is registered as a tool |

## Three deployment profiles

### A. All local

Embedding, rerank and the chat model all served locally (`ollama serve` / `vllm` / any OpenAI-compatible server).

```yaml
llm:
  base_url: http://127.0.0.1:11434/v1
  model: qwen2.5:14b-instruct
  api_key: ""
  reasoning_effort: ""
embedding:
  base_url: http://127.0.0.1:18812/v1
  model: Qwen/Qwen3-Embedding-0.6B
  dims: 1024
rerank:
  enabled: true
  base_url: http://127.0.0.1:18812/v1
  model: Qwen3-Reranker-0.6B
```

### B. Hybrid (default)

Local embedding + rerank (cheap, high volume), hosted LLM (answering + rewrite).

```yaml
llm:
  base_url: https://api.deepseek.com/v1
  model: deepseek-v4-flash
  api_key: ${LLM_API_KEY}
embedding:
  base_url: http://127.0.0.1:18812/v1
  dims: 1024
rerank:
  enabled: true
  base_url: http://127.0.0.1:18812/v1
```

### C. All API

Everything behind HTTPS — set `base_url` / `model` / `api_key` for all three, and make sure the remote embedding
model's `dims` matches the schema (or edit `schema.sql` and re-init a fresh database).

```yaml
embedding:
  base_url: https://api.example.com/v1
  model: text-embedding-3-large
  dims: 3072            # -> schema.sql must declare 3072 and use vector(3072)
  api_key: ${EMBED_API_KEY}
rerank:
  enabled: true
  base_url: https://api.example.com/v1
  model: rerank-model
  api_key: ${RERANK_API_KEY}
  threshold: 0.5        # API rerankers usually return 0-1 already: check before trusting sigmoid
```

> Note on profile C rerank: `threshold` is applied to `sigmoid(score)`. If your API already returns 0–1 probabilities,
> either disable rerank and rely on RRF order, or pick a threshold consistent with `sigmoid(p)`.

## Changing embedding dimensions

`schema.sql` declares `-- dims: 1024` and every `vector(1024)` column. To use another width:

1. edit the header line and every `vector(...)` column,
2. re-init a fresh database (`db init` on a database with a different stored dims is refused, by design),
3. re-ingest (and re-import KG, which recomputes entity vectors).

`db init` refuses to run when `config.embedding.dims` differs from the schema, and `db status` reports the stored
dims so a mismatch is visible before you ingest anything.
