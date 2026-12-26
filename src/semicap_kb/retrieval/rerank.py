"""Rerank: /v1/rerank returns raw logits — squash with sigmoid, then threshold.

The 0.2 threshold in the RAGFlow experiment was on RAGFlow's own 0-1 score, so
it does NOT transfer: re-scan `rerank.threshold` here (sigmoid space).
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence

import httpx
from langsmith import traceable

from ..config import RerankCfg
from .types import Hit


def _strip_self(inputs: dict) -> dict:
    return {k: v for k, v in inputs.items() if k != "self"}


class RerankError(RuntimeError):
    pass


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class RerankClient:
    def __init__(self, cfg: RerankCfg, timeout_s: float = 120.0, retries: int = 3) -> None:
        self.cfg = cfg
        self.retries = retries
        self._client = httpx.Client(timeout=timeout_s, trust_env=False)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> RerankClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @traceable(name="rerank.score", run_type="chain", process_inputs=_strip_self)
    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        """Raw logits, aligned with `documents`."""
        if not documents:
            return []
        url = self.cfg.base_url.rstrip("/") + "/rerank"
        body = {"model": self.cfg.model, "query": query, "documents": list(documents)}
        key = self.cfg.api_key.get_secret_value()
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"

        last: Exception | None = None
        for attempt in range(1, self.retries + 1):
            try:
                resp = self._client.post(url, json=body, headers=headers)
                if resp.status_code >= 500 or resp.status_code == 429:
                    raise httpx.HTTPStatusError(
                        f"{resp.status_code}: {resp.text[:200]}", request=resp.request, response=resp
                    )
                resp.raise_for_status()
                results = resp.json()["results"]
                results = sorted(results, key=lambda r: r.get("index", 0))
                if len(results) != len(documents):
                    raise RerankError(f"expected {len(documents)} scores, got {len(results)}")
                return [float(r["relevance_score"]) for r in results]
            except (httpx.HTTPError, httpx.HTTPStatusError, KeyError, RerankError) as exc:
                last = exc
                if attempt < self.retries:
                    time.sleep(1.5 * attempt)
        raise RerankError(f"rerank failed after {self.retries} attempts: {last}")


def apply_rerank(
    client: RerankClient,
    query: str,
    hits: list[Hit],
    candidates: int,
    threshold: float,
    top_k: int,
) -> tuple[list[Hit], dict]:
    """Rerank the top `candidates` hits; keep sigmoid(logit) >= threshold, cut to top_k."""
    head = hits[:candidates]
    logits = client.score(query, [h.content for h in head])
    scored: list[Hit] = []
    for h, logit in zip(head, logits, strict=True):
        prob = sigmoid(logit)
        h.scores = {**h.scores, "rerank_logit": logit, "rerank_prob": round(prob, 6)}
        h.score = prob
        scored.append(h)
    scored.sort(key=lambda h: -h.score)
    kept = [h for h in scored if h.score >= threshold][:top_k]
    meta = {
        "candidates": len(head),
        "threshold": threshold,
        "kept": len(kept),
        "max_prob": round(max((h.score for h in scored), default=0.0), 4),
        "min_kept_prob": round(min((h.score for h in kept), default=0.0), 4),
    }
    return kept, meta
