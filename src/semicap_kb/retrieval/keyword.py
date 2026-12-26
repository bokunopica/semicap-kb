"""Keyword retrieval: Postgres FTS with the 'simple' dictionary + ts_rank_cd.

Query construction: tokens (latin words / numbers / CJK runs) are OR-ed with
`to_tsquery`, and ts_rank_cd decides the order — AND-ing every token (what
websearch_to_tsquery does) returns nothing as soon as one token is missing,
which happens constantly with mixed Chinese/English rewrite output.

No Chinese segmentation: a CJK run is one token, so a purely Chinese query
matches almost nothing. Chinese recall comes from the rewrite step; with
rewrite off this route degrades to dense-only (see docs/architecture.md).
"""

from __future__ import annotations

import re

import psycopg

from .types import Hit

TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_\-./]*|[\u4e00-\u9fff]+")
STOP = {
    "the",
    "a",
    "an",
    "of",
    "and",
    "or",
    "to",
    "in",
    "on",
    "for",
    "is",
    "are",
    "be",
    "with",
    "what",
    "how",
    "why",
    "which",
    "does",
    "do",
    "it",
    "this",
    "that",
    "at",
    "by",
    "from",
}
MAX_TOKENS = 32

SQL = """
with q as (select to_tsquery('simple', %(tsq)s) as query)
select c.id, c.doc_id, c.page, c.section_path, c.block_type, c.content,
       ts_rank_cd(c.tsv, q.query) as rank
from chunks c, q
where c.tsv @@ q.query
  and c.acl && %(acl)s
order by rank desc, c.id
limit %(k)s
"""


def query_tokens(text: str) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for m in TOKEN_RE.finditer(text or ""):
        tok = m.group(0).lower()
        if tok in STOP and not tok.isdigit():
            continue
        if len(tok) < 2 and not tok.isdigit():
            continue
        if tok in seen:
            continue
        seen.add(tok)
        out.append(tok)
        if len(out) >= MAX_TOKENS:
            break
    return out


def build_tsquery(text: str) -> str:
    toks = query_tokens(text)
    if not toks:
        return ""
    # escape quotes for to_tsquery; tokens are already word/CJK runs
    parts = ["'" + t.replace("'", "''") + "'" for t in toks]
    return " | ".join(parts)


def search(
    conn: psycopg.Connection,
    query: str,
    k: int = 50,
    acl: list[str] | None = None,
) -> list[Hit]:
    tsq = build_tsquery(query)
    if not tsq:
        return []
    rows = conn.execute(SQL, {"tsq": tsq, "k": k, "acl": acl or ["public"]}).fetchall()
    return [
        Hit(
            id=r["id"],
            content=r["content"],
            score=float(r["rank"]),
            source="keyword",
            doc_id=r["doc_id"],
            page=r["page"],
            section_path=r["section_path"],
            block_type=r["block_type"],
            scores={"keyword_rank": float(r["rank"])},
        )
        for r in rows
    ]
