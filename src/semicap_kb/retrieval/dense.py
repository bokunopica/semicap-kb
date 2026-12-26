"""Dense retrieval: pgvector HNSW, cosine distance."""

from __future__ import annotations

from typing import Any

import psycopg
from pgvector import Vector

from .types import Hit

SQL = """
select id, doc_id, page, section_path, block_type, content,
       1 - (embedding <=> %(vec)s) as sim
from chunks
where acl && %(acl)s
order by embedding <=> %(vec)s
limit %(k)s
"""


def search(
    conn: psycopg.Connection,
    vector: list[float],
    k: int = 50,
    min_sim: float = 0.0,
    acl: list[str] | None = None,
) -> list[Hit]:
    rows: list[dict[str, Any]] = conn.execute(
        SQL,
        {
            "vec": Vector(vector) if not isinstance(vector, Vector) else vector,
            "k": k,
            "acl": acl or ["public"],
        },
    ).fetchall()
    hits = []
    for r in rows:
        sim = float(r["sim"])
        if sim < min_sim:
            continue
        hits.append(
            Hit(
                id=r["id"],
                content=r["content"],
                score=sim,
                source="dense",
                doc_id=r["doc_id"],
                page=r["page"],
                section_path=r["section_path"],
                block_type=r["block_type"],
                scores={"dense_sim": sim},
            )
        )
    return hits
