"""Import a triple file ({"triples": [...]}) into kg_entities / kg_triples.

Input record: {"h", "r", "t", "doc", "page", "sec", "ev"}.
  * entity degree = number of triples touching the entity (as head or tail)
  * entity embeddings are recomputed from the entity NAME (never mapped by row
    order — any precomputed vector file's ordering is an implementation detail
    of whoever produced it)
  * idempotent: entities upsert by name, triples inserted only when the
    (head, rel, tail, doc, page) combination is not already present
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

from pgvector import Vector

from ..config import Settings
from ..db import check_schema, connect
from ..providers.embedding import EmbeddingClient


def norm(s: str) -> str:
    """Same normalisation the experiment used for entity-name matching."""
    return " ".join(re.sub(r"[^\w\u4e00-\u9fff]+", " ", s.lower()).split())


def load_triples(path: str | Path) -> list[dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    triples = data["triples"] if isinstance(data, dict) else data
    if not isinstance(triples, list):
        raise ValueError(f"{path}: no 'triples' list found")
    return triples


def entity_degrees(triples: list[dict[str, Any]]) -> dict[str, int]:
    deg: dict[str, int] = {}
    for t in triples:
        for e in (t["h"], t["t"]):
            deg[e] = deg.get(e, 0) + 1
    return deg


def import_kg(
    settings: Settings,
    path: str | Path,
    with_embeddings: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    triples = load_triples(path)
    degrees = entity_degrees(triples)
    names = sorted(degrees, key=lambda e: (-degrees[e], e))

    vectors: list[list[float]] = []
    if with_embeddings:
        with EmbeddingClient(settings.embedding) as ec:
            vectors = ec.embed(names, progress=verbose)

    with connect(settings) as conn:
        check_schema(conn, settings.embedding.dims)
        rows = [
            (name, norm(name), degrees[name], Vector(vec) if vec else None)
            for name, vec in zip(names, vectors, strict=False)
        ]
        with conn.transaction(), conn.cursor() as cur:
            cur.executemany(
                """
                insert into kg_entities (name, norm_name, degree, embedding)
                values (%s, %s, %s, %s)
                on conflict (name) do update set
                    norm_name = excluded.norm_name,
                    degree = excluded.degree,
                    embedding = coalesce(excluded.embedding, kg_entities.embedding)
                """,
                rows,
            )

            inserted = 0
            skipped = 0
            for t in triples:
                cur.execute(
                    """
                    insert into kg_triples (head, rel, tail, doc, page, section, evidence)
                    select %s, %s, %s, %s, %s, %s, %s
                    where not exists (
                        select 1 from kg_triples
                        where head = %s and rel = %s and tail = %s
                          and doc is not distinct from %s and page is not distinct from %s
                    )
                    """,
                    (
                        t["h"],
                        t["r"],
                        t["t"],
                        t.get("doc"),
                        t.get("page"),
                        t.get("sec"),
                        t.get("ev"),
                        t["h"],
                        t["r"],
                        t["t"],
                        t.get("doc"),
                        t.get("page"),
                    ),
                )
                if cur.rowcount:
                    inserted += 1
                else:
                    skipped += 1

        n_ent = conn.execute("select count(*) as n from kg_entities").fetchone()["n"]
        n_tri = conn.execute("select count(*) as n from kg_triples").fetchone()["n"]
        n_emb = conn.execute("select count(*) as n from kg_entities where embedding is not null").fetchone()[
            "n"
        ]

    result = {
        "input_triples": len(triples),
        "input_entities": len(degrees),
        "triples_inserted": inserted,
        "triples_skipped": skipped,
        "kg_entities": n_ent,
        "kg_triples": n_tri,
        "entities_with_embedding": n_emb,
    }
    if verbose:
        print(json.dumps(result, ensure_ascii=False, indent=2), file=sys.stderr)
    return result


def cli_import_kg(settings: Settings, path: str, no_embeddings: bool = False) -> int:
    p = Path(path).expanduser()
    if not p.exists():
        print(f"error: file not found: {p}", file=sys.stderr)
        return 1
    result = import_kg(settings, p, with_embeddings=not no_embeddings)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0
