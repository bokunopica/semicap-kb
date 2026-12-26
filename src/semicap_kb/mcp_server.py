"""MCP server (mcp 2.x `MCPServer`): tools over the KB.

Tools
    kb_answer(question, mode="full", groups=None) -> {answer, refused, citations, ...}
    kb_search(query, top_k=5, mode="full")        -> chunks, no LLM
    kb_stats()                                    -> counts + embedding info
    kb_list_documents()                           -> documents with page/chunk counts
    kb_ingest(path)                               -> only when mcp.allow_ingest is true

Run:
    semicap-kb-mcp                       # stdio (from config.mcp.transport)
    semicap-kb-mcp --transport http      # streamable HTTP at http://127.0.0.1:8766/mcp
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

from . import __version__
from .config import Settings, load_settings
from .db import collect_stats, list_documents
from .graph.run import ask
from .retrieval.search import run_search


def build_server(settings: Settings) -> MCPServer:
    server = MCPServer(
        name="semicap-kb",
        version=__version__,
        instructions=(
            "Knowledge base of semiconductor equipment manuals. Use kb_answer for grounded "
            "answers with citations; kb_search to inspect raw chunks without an LLM call."
        ),
    )

    @server.tool()
    def kb_answer(question: str, mode: str = "full", groups: list[str] | None = None) -> dict[str, Any]:
        """Answer a question from the knowledge base.

        Returns the answer (Chinese, with [ID:n] citations), whether it was refused,
        and the citation table. `mode`: 'full' (hybrid) or 'simple' (dense only).
        `groups`: extra ACL groups the caller may read (default: public only).
        """
        if mode not in ("full", "simple"):
            return {"error": f"unknown mode: {mode} (use 'full' or 'simple')"}
        return ask(settings, question, mode=mode, groups=groups)

    @server.tool()
    def kb_search(query: str, top_k: int = 5, mode: str = "full") -> dict[str, Any]:
        """Retrieve passages for a query without calling the answering LLM."""
        if mode not in ("full", "simple"):
            return {"error": f"unknown mode: {mode} (use 'full' or 'simple')"}
        result = run_search(settings, query, top_k=top_k, mode=mode)
        return {
            "query": result["question"],
            "rewritten": result["retrieval_query"],
            "rewrite_mode": result["rewrite_mode"],
            "routes": result["routes"],
            "rerank": result["rerank"],
            "hits": [
                {
                    k: h[k]
                    for k in (
                        "id",
                        "doc_id",
                        "page",
                        "section_path",
                        "block_type",
                        "score",
                        "source",
                        "content",
                    )
                }
                for h in result["hits"]
            ],
        }

    @server.tool()
    def kb_stats() -> dict[str, Any]:
        """Counts of documents / chunks / KG rows, plus the embedding model and dims."""
        return collect_stats(settings)

    @server.tool()
    def kb_list_documents() -> dict[str, Any]:
        """List ingested documents with page and chunk counts."""
        docs = list_documents(settings)
        return {"documents": docs, "count": len(docs)}

    if settings.mcp.allow_ingest:

        @server.tool()
        def kb_ingest(path: str, doc_id: str | None = None, title: str | None = None) -> dict[str, Any]:
            """Ingest a page-marked markdown file into the knowledge base."""
            from .ingest.pipeline import ingest_file

            p = Path(path).expanduser()
            if not p.exists():
                return {"error": f"file not found: {p}"}
            return ingest_file(settings, p, doc_id=doc_id, title=title, dry_run=False)

    return server


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="semicap-kb-mcp", description="semicap-kb MCP server")
    ap.add_argument("--transport", choices=["stdio", "http"], default=None, help="override mcp.transport")
    ap.add_argument("--host", default=None)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("-c", "--config", default=None)
    ap.add_argument("--version", action="version", version=f"semicap-kb-mcp {__version__}")
    args = ap.parse_args(argv)

    settings = load_settings(args.config)
    transport = args.transport or settings.mcp.transport
    host = args.host or settings.mcp.host
    port = args.port or settings.mcp.port
    server = build_server(settings)

    if transport == "stdio":
        print("semicap-kb MCP server on stdio", file=sys.stderr)
        server.run(transport="stdio")
    else:
        print(f"semicap-kb MCP server on http://{host}:{port}/mcp", file=sys.stderr)
        server.run(transport="streamable-http", host=host, port=port, streamable_http_path="/mcp")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
