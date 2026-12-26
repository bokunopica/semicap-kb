"""KG retrieval: entity linking -> 1+1 hop neighborhood -> one text block per entity.

Ported from the experiment's eval_kg_triples.py:
  * linking (rule mode): alarm-code regex, then entity-name containment for
    long, low-degree names; optional vector leg (link_mode vector/both)
  * neighborhood: BFS from each linked entity, 1 hop then 1 more, at most
    `kg.max_triples` triples, generic entities (degree > MAX_DEG) never expanded
  * `kg.require_code`: a neighborhood is only injected when the linked entity is
    adjacent to an alarm code (stops "equipment"/"bath temperature" style
    entities from dragging in unrelated triples)
  * render: `{h} —{REL}(中文)→ {t}  [doc p.page] 证据: {ev[:120]}`
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

import psycopg
from pgvector import Vector

from ..config import Settings
from ..kg.import_kg import norm

CODE_RE = re.compile(r"\bE(0[1-9]|1[0-6])\b")
REL_CN = {
    "CAUSE": "原因",
    "FIX": "处置",
    "SYMPTOM": "现象",
    "DISPLAY": "显示",
    "PROTECT": "保护动作",
    "PART_OF": "属于",
    "REQUIRES": "要求",
    "PARAM": "参数",
    "STEP": "步骤",
    "LOCATED_IN": "位置",
    "WARNING": "警告",
    "MENTIONS": "提及",
}

STR_MIN_LEN = 10
STR_MAX_DEG = 3
MAX_DEG = 25
ENT_TOPK = 3
MAX_LINKED = 4

Adjacent = dict[str, list[dict[str, Any]]]


def _adjacent(conn: psycopg.Connection, cache: Adjacent, entity: str) -> list[dict[str, Any]]:
    if entity not in cache:
        cache[entity] = conn.execute(
            """
            select id, head, rel, tail, doc, page, section, evidence
            from kg_triples where head = %s or tail = %s order by id
            """,
            (entity, entity),
        ).fetchall()
    return cache[entity]


def _degree(conn: psycopg.Connection, cache: dict[str, int], entity: str) -> int:
    if entity not in cache:
        row = conn.execute("select degree from kg_entities where name = %s", (entity,)).fetchone()
        cache[entity] = int(row["degree"]) if row else 99
    return cache[entity]


def link_entities(
    conn: psycopg.Connection,
    query: str,
    mode: str = "rule",
    entity_sim_threshold: float = 0.72,
    qvec: list[float] | None = None,
    ent_topk: int = ENT_TOPK,
    max_deg: int = MAX_DEG,
    str_min_len: int = STR_MIN_LEN,
    str_max_deg: int = STR_MAX_DEG,
) -> list[tuple[int, str, float]]:
    """Return [(priority, entity, score)] sorted by (priority, -score).

    priority 0 = alarm code, 1 = name containment, 2 = entity-name vector.
    """
    linked: list[tuple[int, str, float]] = []
    seen: set[str] = set()
    cache: Adjacent = {}

    if mode in ("rule", "both"):
        for m in CODE_RE.finditer(query.upper()):
            code = "E" + m.group(1)
            if code in seen:
                continue
            if _adjacent(conn, cache, code):
                seen.add(code)
                linked.append((0, code, 1.0))

        qn = norm(query)
        rows = conn.execute(
            "select name from kg_entities where degree <= %s and length(name) >= %s",
            (str_max_deg, str_min_len),
        ).fetchall()
        for r in rows:
            name = r["name"]
            if name in seen:
                continue
            ne = norm(name)
            if len(ne) >= str_min_len and ne in qn:
                seen.add(name)
                linked.append((1, name, float(len(ne))))

    if mode in ("vector", "both") and qvec is not None:
        vec = Vector(qvec)
        rows = conn.execute(
            """
            select name, degree, 1 - (embedding <=> %s) as sim
            from kg_entities where embedding is not null
            order by embedding <=> %s limit %s
            """,
            (vec, vec, ent_topk * 4),
        ).fetchall()
        got = 0
        for r in rows:
            if r["name"] in seen or int(r["degree"]) > max_deg or float(r["sim"]) < entity_sim_threshold:
                continue
            seen.add(r["name"])
            linked.append((2, r["name"], float(r["sim"])))
            got += 1
            if got >= ent_topk:
                break

    linked.sort(key=lambda x: (x[0], -x[2]))
    return linked


def neighborhood(
    conn: psycopg.Connection,
    linked: list[tuple[int, str, float]],
    max_triples: int = 14,
    max_deg: int = MAX_DEG,
    require_code: bool = True,
    max_linked: int = MAX_LINKED,
) -> list[dict[str, Any]]:
    """Expand linked entities into triples (1+1 hops, capped) and render blocks."""
    used: set[int] = set()
    cache: Adjacent = {}
    deg_cache: dict[str, int] = {}
    blocks: list[dict[str, Any]] = []

    for prio, entity, _score in linked[:max_linked]:
        queue: list[str] = [entity]
        seen_e: set[str] = {entity}
        picked: list[dict[str, Any]] = []
        picked_ids: set[int] = set()

        while queue and len(picked) < max_triples:
            cur = queue.pop(0)
            for t in _adjacent(conn, cache, cur):
                tid = int(t["id"])
                if tid in used or tid in picked_ids:
                    continue
                picked.append(t)
                picked_ids.add(tid)
                for nb in (t["head"], t["tail"]):
                    if nb not in seen_e and _degree(conn, deg_cache, nb) <= max_deg:
                        seen_e.add(nb)
                        queue.append(nb)
                if len(picked) >= max_triples:
                    break

        if require_code:
            adj_code = False
            for t in _adjacent(conn, cache, entity):
                other = t["tail"] if t["head"] == entity else t["head"]
                if CODE_RE.search(entity.upper()) or CODE_RE.search(other.upper()):
                    adj_code = True
                    break
            if not adj_code:
                continue

        fresh = [t for t in picked if int(t["id"]) not in used]
        if not fresh:
            continue
        for t in fresh:
            used.add(int(t["id"]))
        blocks.append(
            {
                "entity": entity,
                "prio": prio,
                "n_triples": len(fresh),
                "text": render_block(entity, fresh),
            }
        )
    return blocks


def render_block(entity: str, triples: list[dict[str, Any]]) -> str:
    lines = []
    for t in triples:
        rel = f"{t['rel']}({REL_CN.get(t['rel'], t['rel'])})"
        ev = (t.get("evidence") or "")[:120]
        lines.append(
            f"{t['head']} —{rel}→ {t['tail']}  [{t['doc']} p.{t['page']}] 证据: {ev}"
        )
    return f"实体 {entity} 的 KG 邻域：\n" + "\n".join(lines)


def search(settings: Settings, conn: psycopg.Connection, query: str) -> list[Any]:
    """KG route: returns Hit objects (source='kg'), one per entity neighborhood."""
    from ..retrieval.types import Hit

    cfg = settings.kg
    qvec = None
    if cfg.link_mode in ("vector", "both"):
        from ..providers.embedding import EmbeddingClient

        with EmbeddingClient(settings.embedding) as ec:
            qvec = ec.embed_one(query)

    linked = link_entities(
        conn,
        query,
        mode=cfg.link_mode,
        entity_sim_threshold=cfg.entity_sim_threshold,
        qvec=qvec,
    )
    if not linked:
        return []

    blocks = neighborhood(
        conn,
        linked,
        max_triples=cfg.max_triples,
        require_code=cfg.require_code,
    )
    hits = []
    for b in blocks:
        hits.append(
            Hit(
                id=f"kg:{b['entity']}",
                content=b["text"],
                score=0.0,
                source="kg",
                doc_id=None,
                page=None,
                section_path=f"KG 邻域: {b['entity']}",
                block_type="kg_triple",
                scores={
                    "entity": b["entity"],
                    "prio": b["prio"],
                    "n_triples": b["n_triples"],
                },
            )
        )
    return hits
