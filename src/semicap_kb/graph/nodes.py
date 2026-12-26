"""Graph nodes. Each node takes the state dict and returns a partial update.

Flow:
    route -> rewrite (skippable) -> [dense ∥ keyword ∥ kg] -> rrf_fuse
          -> rerank -> filter -> (empty -> refuse) -> generate -> validate
          -> (ok -> END | retry once -> refuse)
mode='simple' skips rewrite / fusion / rerank: dense -> generate.
"""

from __future__ import annotations

import re
from typing import Any

from ..config import Settings
from ..constants import REFUSAL_TEXT
from ..db import DB
from ..providers.embedding import EmbeddingClient
from ..providers.llm import LLMClient
from ..retrieval import dense as dense_mod
from ..retrieval import keyword as keyword_mod
from ..retrieval import kg as kg_mod
from ..retrieval.fusion import rrf_fuse as rrf_fuse_fn
from ..retrieval.rerank import RerankClient, sigmoid
from ..retrieval.rewrite import rewrite_question
from ..retrieval.types import Hit
from .prompts import SYSTEM_PROMPT, build_citations, format_knowledge
from .state import KBState

CITATION_ID_RE = re.compile(r"\[ID:(\d+)\]")


def hit_from_dict(d: dict[str, Any]) -> Hit:
    return Hit(
        id=d["id"],
        content=d["content"],
        score=float(d.get("score") or 0.0),
        source=d.get("source") or "",
        doc_id=d.get("doc_id"),
        page=d.get("page"),
        section_path=d.get("section_path"),
        block_type=d.get("block_type"),
        scores=dict(d.get("scores") or {}),
    )


class Nodes:
    def __init__(self, settings: Settings, db: DB) -> None:
        self.s = settings
        self.db = db
        self.depth = max(settings.rerank.candidates, settings.retrieval.top_k, 20)

    # -- routing ----------------------------------------------------------- #
    def route(self, state: KBState) -> dict[str, Any]:
        mode = state.get("mode") or "full"
        return {
            "mode": mode,
            "attempts": 0,
            "refused": False,
            "trace": [{"node": "route", "mode": mode}],
        }

    # -- rewrite ----------------------------------------------------------- #
    def rewrite(self, state: KBState) -> dict[str, Any]:
        question = state["question"]
        mode = self.s.rewrite.mode if state.get("mode") == "full" else "off"
        if mode == "off":
            return {
                "rewritten": question,
                "rewrite_mode": None,
                "trace": [{"node": "rewrite", "skipped": True}],
            }
        with LLMClient(self.s.llm) as llm:
            rw = rewrite_question(llm, question, mode)
        return {
            "rewritten": rw["retrieval_query"],
            "rewrite_mode": rw["mode_used"],
            "trace": [
                {
                    "node": "rewrite",
                    "mode": rw["mode_used"],
                    "rewritten": rw["rewritten"],
                    "failed": rw.get("failed", False),
                }
            ],
        }

    # -- retrieval routes -------------------------------------------------- #
    def dense(self, state: KBState) -> dict[str, Any]:
        query = state.get("rewritten") or state["question"]
        with self.db.conn() as conn, EmbeddingClient(self.s.embedding) as ec:
            qvec = ec.embed_one(query)
            hits = dense_mod.search(
                conn,
                qvec,
                k=self.depth,
                min_sim=self.s.retrieval.dense_min_sim,
                acl=state.get("acl"),
            )
        if state.get("mode") == "simple":
            top = hits[: self.s.retrieval.top_k]
            return {
                "dense_hits": [h.to_dict() for h in hits],
                "contexts": [h.to_dict() for h in top],
                "trace": [{"node": "dense", "n": len(hits), "simple": True}],
            }
        return {
            "dense_hits": [h.to_dict() for h in hits],
            "trace": [{"node": "dense", "n": len(hits)}],
        }

    def keyword(self, state: KBState) -> dict[str, Any]:
        query = state.get("rewritten") or state["question"]
        with self.db.conn() as conn:
            hits = keyword_mod.search(conn, query, k=self.depth, acl=state.get("acl"))
        return {
            "keyword_hits": [h.to_dict() for h in hits],
            "trace": [{"node": "keyword", "n": len(hits)}],
        }

    def kg(self, state: KBState) -> dict[str, Any]:
        if not self.s.kg.enabled:
            return {"kg_hits": [], "trace": [{"node": "kg", "skipped": True}]}
        with self.db.conn() as conn:
            hits = kg_mod.search(self.s, conn, state["question"])
        return {
            "kg_hits": [h.to_dict() for h in hits],
            "trace": [{"node": "kg", "n": len(hits), "entities": [h.id for h in hits]}],
        }

    # -- fusion ------------------------------------------------------------ #
    def rrf_fuse(self, state: KBState) -> dict[str, Any]:
        routes = {
            "dense": [hit_from_dict(d) for d in state.get("dense_hits") or []],
            "keyword": [hit_from_dict(d) for d in state.get("keyword_hits") or []],
            "kg": [hit_from_dict(d) for d in state.get("kg_hits") or []],
        }
        rc = self.s.retrieval
        fused = rrf_fuse_fn(
            routes,
            {"dense": rc.dense_weight, "keyword": rc.keyword_weight, "kg": rc.kg_weight},
            k=rc.rrf_k,
        )
        return {
            "fused": [h.to_dict() for h in fused],
            "trace": [
                {
                    "node": "rrf_fuse",
                    "routes": {k: len(v) for k, v in routes.items()},
                    "fused": len(fused),
                }
            ],
        }

    # -- rerank ------------------------------------------------------------ #
    def rerank(self, state: KBState) -> dict[str, Any]:
        fused = [hit_from_dict(d) for d in state.get("fused") or []]
        if not fused:
            return {"reranked": [], "trace": [{"node": "rerank", "skipped": True, "why": "no candidates"}]}
        if not self.s.rerank.enabled:
            return {
                "reranked": [h.to_dict() for h in fused],
                "trace": [{"node": "rerank", "skipped": True, "why": "disabled"}],
            }
        head = fused[: self.s.rerank.candidates]
        query = state.get("rewritten") or state["question"]
        with RerankClient(self.s.rerank) as rc:
            logits = rc.score(query, [h.content for h in head])
        for h, logit in zip(head, logits, strict=True):
            prob = sigmoid(logit)
            h.scores = {**h.scores, "rerank_logit": round(logit, 4), "rerank_prob": round(prob, 6)}
            h.score = prob
        head.sort(key=lambda h: -h.score)
        return {
            "reranked": [h.to_dict() for h in head],
            "trace": [
                {
                    "node": "rerank",
                    "candidates": len(head),
                    "max_prob": round(max(h.score for h in head), 4),
                }
            ],
        }

    # -- threshold filter -------------------------------------------------- #
    def filter(self, state: KBState) -> dict[str, Any]:
        reranked = [hit_from_dict(d) for d in state.get("reranked") or []]
        r = self.s.rerank
        top_k = self.s.retrieval.top_k
        if r.enabled:
            kept = [h for h in reranked if h.score >= r.threshold][:top_k]
        else:
            kept = reranked[:top_k]
        return {
            "contexts": [h.to_dict() for h in kept],
            "trace": [
                {
                    "node": "filter",
                    "threshold": r.threshold if r.enabled else None,
                    "kept": len(kept),
                }
            ],
        }

    # -- generate ---------------------------------------------------------- #
    def generate(self, state: KBState) -> dict[str, Any]:
        contexts = state.get("contexts") or []
        attempt = int(state.get("attempts") or 0) + 1
        if not contexts:
            return {
                "answer": "",
                "citations": [],
                "attempts": attempt,
                "trace": [{"node": "generate", "attempt": attempt, "skipped": True}],
            }
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT.format(knowledge=format_knowledge(contexts))},
            {"role": "user", "content": state["question"]},
        ]
        with LLMClient(self.s.llm) as llm:
            answer = llm.chat_soft(messages, fallback="")
        return {
            "answer": answer,
            "citations": build_citations(contexts),
            "attempts": attempt,
            "trace": [
                {
                    "node": "generate",
                    "attempt": attempt,
                    "contexts": len(contexts),
                    "answer_chars": len(answer),
                }
            ],
        }

    # -- validate ---------------------------------------------------------- #
    def validate(self, state: KBState) -> dict[str, Any]:
        answer = (state.get("answer") or "").strip()
        contexts = state.get("contexts") or []
        if answer == REFUSAL_TEXT:
            return {
                "valid": True,
                "refused": True,
                "citations": [],
                "trace": [{"node": "validate", "ok": True, "refusal": True}],
            }
        if not answer:
            return {"valid": False, "trace": [{"node": "validate", "ok": False, "why": "empty answer"}]}
        ids = [int(m) for m in CITATION_ID_RE.findall(answer)]
        bad = sorted({i for i in ids if i < 0 or i >= len(contexts)})
        if bad:
            return {
                "valid": False,
                "trace": [{"node": "validate", "ok": False, "why": f"citation out of range: {bad}"}],
            }
        return {"valid": True, "trace": [{"node": "validate", "ok": True, "n_ids": len(ids)}]}

    # -- refuse ------------------------------------------------------------ #
    def refuse(self, state: KBState) -> dict[str, Any]:
        return {
            "answer": REFUSAL_TEXT,
            "refused": True,
            "citations": [],
            "trace": [
                {
                    "node": "refuse",
                    "why": "no contexts" if not state.get("contexts") else "validation",
                }
            ],
        }
