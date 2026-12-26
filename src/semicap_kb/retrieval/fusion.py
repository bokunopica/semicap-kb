"""Weighted Reciprocal Rank Fusion.

    score(item) = Σ_routes  weight(route) / (rrf_k + rank_in_route)

Identical passages coming from several routes are merged (one entry, summed
score). Ranking is deterministic: ties break on first-seen route order.
"""

from __future__ import annotations

import hashlib
import re

from .types import Hit

DEFAULT_WEIGHTS = {"dense": 1.0, "keyword": 0.5, "kg": 0.5}


def content_key(text: str) -> str:
    """Dedupe key: whitespace-normalised content."""
    norm = re.sub(r"\s+", " ", text).strip()
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()


def rrf_fuse(
    routes: dict[str, list[Hit]],
    weights: dict[str, float] | None = None,
    k: int = 60,
) -> list[Hit]:
    weights = {**DEFAULT_WEIGHTS, **(weights or {})}
    bucket: dict[str, Hit] = {}
    order: dict[str, int] = {}
    for route, hits in routes.items():
        w = float(weights.get(route, 1.0))
        if w <= 0:
            continue
        for rank, h in enumerate(hits, 1):
            contrib = w / (k + rank)
            key = content_key(h.content)
            if key in bucket:
                cur = bucket[key]
                cur.score += contrib
                cur.scores[f"{route}_rank"] = rank
                cur.scores.setdefault("routes", [cur.source])
                if route not in cur.scores["routes"]:
                    cur.scores["routes"].append(route)
                cur.source = "+".join(cur.scores["routes"])
            else:
                merged = Hit(**{**h.__dict__})
                merged.score = contrib
                merged.scores = {
                    **h.scores,
                    f"{route}_rank": rank,
                    "routes": [route],
                }
                merged.source = route
                bucket[key] = merged
                order[key] = len(order)
    fused = list(bucket.values())
    fused.sort(key=lambda h: (-h.score, order[content_key(h.content)]))
    return fused
