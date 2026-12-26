"""Search orchestration: rewrite -> dense | keyword | kg -> RRF -> rerank."""

from __future__ import annotations

import json
import sys
import time
from typing import Any

from ..config import Settings
from ..db import connect
from ..providers.embedding import EmbeddingClient
from ..providers.llm import LLMClient
from . import dense, keyword
from .fusion import rrf_fuse
from .rerank import RerankClient, apply_rerank
from .rewrite import rewrite_question
from .types import Hit


def _kg_route(settings: Settings, conn: Any, query: str) -> list[Hit]:
    """KG hit list (P4). Silently skipped when disabled."""
    if not settings.kg.enabled:
        return []
    try:
        from ..retrieval import kg as kg_mod
    except ImportError:  # pragma: no cover - kg layer not built yet
        return []
    return kg_mod.search(settings, conn, query)


def run_search(
    settings: Settings,
    query: str,
    top_k: int | None = None,
    mode: str = "full",
    rewrite_mode: str | None = None,
    use_rerank: bool | None = None,
) -> dict[str, Any]:
    """Retrieve contexts for `query`.

    mode='simple': dense only — no rewrite, no keyword, no KG, no rerank.
    mode='full'  : rewrite -> dense + keyword (+ kg) -> weighted RRF -> rerank.
    """
    t0 = time.time()
    top_k = top_k or settings.retrieval.top_k
    rewrite_mode = rewrite_mode or settings.rewrite.mode
    use_rerank = settings.rerank.enabled if use_rerank is None else use_rerank
    rcfg = settings.retrieval

    trace: dict[str, Any] = {"mode": mode}

    if mode == "simple":
        with connect(settings) as conn, EmbeddingClient(settings.embedding) as ec:
            qv = ec.embed_one(query)
            hits = dense.search(conn, qv, k=top_k, min_sim=rcfg.dense_min_sim)
        trace["routes"] = {"dense": len(hits)}
        trace["ms"] = round((time.time() - t0) * 1000)
        return {
            "question": query,
            "retrieval_query": query,
            "rewrite_mode": None,
            "routes": trace["routes"],
            "rerank": None,
            "hits": [h.to_dict() for h in hits[:top_k]],
            "trace": trace,
        }

    # --- rewrite ---------------------------------------------------------- #
    retrieval_query = query
    rw: dict[str, Any] = {"mode_used": None, "rewritten": False}
    if rewrite_mode != "off":
        with LLMClient(settings.llm) as llm:
            rw = rewrite_question(llm, query, rewrite_mode)
        retrieval_query = rw["retrieval_query"]
    trace["rewrite"] = {
        "mode_used": rw.get("mode_used"),
        "rewritten": rw.get("rewritten", False),
        "failed": rw.get("failed", False),
        "query": retrieval_query,
    }

    # --- routes ----------------------------------------------------------- #
    depth = max(settings.rerank.candidates, top_k, 20) if use_rerank else top_k
    with connect(settings) as conn, EmbeddingClient(settings.embedding) as ec:
        qvec = ec.embed_one(retrieval_query)
        dense_hits = dense.search(conn, qvec, k=depth, min_sim=rcfg.dense_min_sim)
        kw_hits = keyword.search(conn, retrieval_query, k=depth)
        kg_hits = _kg_route(settings, conn, query)

    routes = {"dense": dense_hits, "keyword": kw_hits, "kg": kg_hits}
    trace["routes"] = {k: len(v) for k, v in routes.items() if v or k != "kg"}

    # --- fusion ----------------------------------------------------------- #
    weights = {
        "dense": rcfg.dense_weight,
        "keyword": rcfg.keyword_weight,
        "kg": rcfg.kg_weight,
    }
    fused = rrf_fuse(routes, weights, k=rcfg.rrf_k)
    trace["fused"] = len(fused)

    # --- rerank / cut ----------------------------------------------------- #
    rerank_meta: dict[str, Any] | None = None
    if use_rerank and fused:
        with RerankClient(settings.rerank) as rc:
            hits, rerank_meta = apply_rerank(
                rc,
                retrieval_query,
                fused,
                candidates=settings.rerank.candidates,
                threshold=settings.rerank.threshold,
                top_k=top_k,
            )
        trace["rerank"] = rerank_meta
    else:
        hits = fused[:top_k]
        trace["rerank"] = {"enabled": False}

    trace["ms"] = round((time.time() - t0) * 1000)
    return {
        "question": query,
        "retrieval_query": retrieval_query,
        "rewrite_mode": rw.get("mode_used"),
        "routes": trace["routes"],
        "rerank": rerank_meta,
        "hits": [h.to_dict() for h in hits],
        "trace": trace,
    }


def cli_search(
    settings: Settings,
    query: str,
    top_k: int | None = None,
    mode: str = "full",
    as_json: bool = False,
    rewrite_mode: str | None = None,
    use_rerank: bool | None = None,
) -> int:
    result = run_search(
        settings, query, top_k=top_k, mode=mode, rewrite_mode=rewrite_mode, use_rerank=use_rerank
    )
    if as_json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    tr = result["trace"]
    print(f"question : {result['question']}")
    if result["rewrite_mode"]:
        print(f"rewrite  : [{result['rewrite_mode']}] {result['retrieval_query']}")
    print(
        f"routes   : {json.dumps(result['routes'], ensure_ascii=False)}"
        f"  fused={tr.get('fused')}  {tr.get('ms')}ms"
    )
    if result["rerank"]:
        r = result["rerank"]
        print(
            f"rerank   : candidates={r['candidates']} threshold={r['threshold']} "
            f"kept={r['kept']} max_prob={r['max_prob']}"
        )
    for i, h in enumerate(result["hits"], 1):
        src = h["source"]
        prob = h["scores"].get("rerank_prob")
        tail = f" prob={prob}" if prob is not None else f" score={round(h['score'], 5)}"
        print(f"\n[{i}] {h['id']} ({src}){tail}")
        print(f"    {h['doc_id']} p.{h['page']} | {h['section_path']} | {h['block_type']}")
        print(f"    {h['content'][:300].replace(chr(10), ' ')}")
    if not result["hits"]:
        print("(no hits above threshold)", file=sys.stderr)
    return 0
