# MCP server

`semicap-kb-mcp` exposes the KB over the Model Context Protocol (server library: `mcp` 2.x, `MCPServer`).

## Transports

```bash
semicap-kb-mcp                                   # stdio (default from config.mcp.transport)
semicap-kb-mcp --transport http                  # streamable HTTP, http://127.0.0.1:8766/mcp
semicap-kb-mcp --transport http --host 0.0.0.0 --port 8766
semicap-kb-mcp -c /path/to/config.yaml           # explicit config file
```

`-c` matters: the server resolves `config.yaml` (and the `.env` next to it) from the working directory or
`$SEMICAP_KB_CONFIG`. Pass the absolute path when the client spawns the process elsewhere.

## Tools

| tool | arguments | returns |
|---|---|---|
| `kb_answer` | `question: str`, `mode: "full" \| "simple" = "full"`, `groups: list[str] \| null` | `{question, answer, refused, citations[], rewritten, rewrite_mode, attempts, mode, contexts[], trace[], ms}` |
| `kb_search` | `query: str`, `top_k: int = 5`, `mode: "full" \| "simple" = "full"` | `{query, rewritten, rewrite_mode, routes, rerank, hits[]}` (no LLM generation) |
| `kb_stats` | – | `{counts, chunks_by_block_type, embedding, documents[]}` |
| `kb_list_documents` | – | `{documents[], count}` |
| `kb_ingest` | `path`, `doc_id?`, `title?` | ingest result — **only registered when `mcp.allow_ingest: true`** |

`groups` is the caller's extra ACL groups: fragments are filtered with `acl && ARRAY['public', ...groups]`.
Every chunk ingested today carries `{public}`, so this is a hook for row-level filtering, not an auth system.

### `kb_answer` response

```json
{
  "question": "UO1200 报警 E01 的原因是什么？",
  "answer": "……原因是 System RAM error [ID:0][ID:1]。",
  "refused": false,
  "citations": [
    {"n": 0, "chunk_id": "kg:E01", "doc": null, "page": null, "section_path": "KG 邻域: E01", "score": 0.99},
    {"n": 1, "chunk_id": "uo1200:p60:236", "doc": "uo1200", "page": 60, "section_path": "…", "score": 0.98}
  ],
  "rewritten": "UO1200（model UO1200）的报警 E01（alarm E01）的原因（cause）是什么？",
  "rewrite_mode": "exp",
  "attempts": 1,
  "mode": "full",
  "contexts": [{"id": "kg:E01", "doc": null, "page": null, "score": 0.99}],
  "trace": [
    {"node": "route", "mode": "full"},
    {"node": "rewrite", "mode": "exp", "rewritten": true, "failed": false},
    {"node": "dense", "n": 64},
    {"node": "keyword", "n": 44},
    {"node": "kg", "n": 1, "entities": ["kg:E01"]},
    {"node": "rrf_fuse", "routes": {"dense": 64, "keyword": 44, "kg": 1}, "fused": 107},
    {"node": "rerank", "candidates": 64, "max_prob": 0.9988},
    {"node": "filter", "threshold": 0.2, "kept": 5},
    {"node": "generate", "attempt": 1, "contexts": 5, "answer_chars": 188},
    {"node": "validate", "ok": true, "n_ids": 4}
  ],
  "ms": 4800
}
```

When the KB has no grounding the answer is the refusal sentence, `refused: true`, and `citations: []`:

```json
{"answer": "手册里没有找到相关内容。", "refused": true, "citations": [], "attempts": 1}
```

`citations[].n` matches the `[ID:n]` markers in the answer. A KG neighborhood has `doc: null` (it can span pages);
tell them apart by `section_path` starting with `KG`.

## Client configuration

```json
{
  "mcpServers": {
    "semicap-kb": {
      "command": "/absolute/path/to/semicap-kb/.venv/bin/semicap-kb-mcp",
      "args": ["-c", "/absolute/path/to/semicap-kb/config.yaml"],
      "timeout": 120,
      "connect_timeout": 30
    }
  }
}
```

For HTTP:

```json
{
  "mcpServers": {
    "semicap-kb": {
      "url": "http://127.0.0.1:8766/mcp",
      "timeout": 120
    }
  }
}
```

Notes:

- stdio clients usually pass a filtered environment; the server does not need `LLM_API_KEY` in its env if the key
  lives in the `.env` next to the config file.
- `kb_answer` costs one rewrite call + one answering call (~3–5 s with the default providers); set the client timeout
  to ≥ 120 s, or use `kb_search` (no LLM) for fast lookups.
- `mode: "simple"` uses dense retrieval only — useful when the rerank service or the rewrite model is unavailable.

## Quick self-check

```bash
semicap-kb-mcp --transport http -c $PWD/config.yaml &
python - <<'PY'
import asyncio, json
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

async def main():
    async with streamable_http_client("http://127.0.0.1:8766/mcp") as (read, write, *_):
        async with ClientSession(read, write) as s:
            await s.initialize()
            print([t.name for t in (await s.list_tools()).tools])
            r = await s.call_tool("kb_stats", {})
            print(r.content[0].text[:200])

asyncio.run(main())
PY
```
