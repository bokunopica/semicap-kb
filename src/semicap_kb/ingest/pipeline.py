"""Ingest pipeline: markdown -> chunks -> embeddings -> upsert (idempotent per doc)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from ..config import Settings
from ..db import connect, delete_document_chunks, insert_chunks, upsert_document
from ..providers.embedding import EmbeddingClient
from .chunk import assign_ids, chunk_markdown, chunk_stats

PAGE_MARK = "<!-- page "


def ingest_file(
    settings: Settings,
    path: Path,
    doc_id: str | None = None,
    title: str | None = None,
    dry_run: bool = False,
    verbose: bool = True,
) -> dict:
    text = path.read_text(encoding="utf-8")
    doc_id = doc_id or path.stem
    title = title or doc_id
    chunks = assign_ids(doc_id, chunk_markdown(text, settings.chunk, doc_id=doc_id))
    stats = chunk_stats(chunks)
    pages = text.count(PAGE_MARK)

    result = {
        "doc_id": doc_id,
        "path": str(path),
        "pages": pages,
        **stats,
        "dry_run": dry_run,
    }
    if verbose:
        print(
            f"{doc_id}: pages={pages} chunks={stats['chunks']} "
            f"types={json.dumps(stats['by_type'], ensure_ascii=False)} "
            f"mean_chars={stats['mean_chars']}",
            file=sys.stderr,
        )

    if dry_run:
        return result

    doc = {
        "id": doc_id,
        "title": title,
        "source": str(path),
        "pages": pages,
        "content_hash": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
        "meta": {"ingest": "pp_md", "chunks": stats["chunks"]},
    }

    with EmbeddingClient(settings.embedding) as ec:
        vectors = ec.embed([c.content for c in chunks], progress=verbose)

    rows = []
    for c, vec in zip(chunks, vectors, strict=True):
        page = c.page if c.page is not None else 0
        rows.append(
            {
                "id": f"{doc_id}:p{page}:{c.seq:03d}",
                "doc_id": doc_id,
                "page": c.page,
                "section_path": c.section_path,
                "block_type": c.block_type,
                "seq": c.seq,
                "content": c.content,
                "content_hash": c.content_hash,
                "acl": ["public"],
                "meta": {k: v for k, v in c.meta.items() if k != "chunk_id"},
                "embedding": vec,
            }
        )

    with connect(settings) as conn:
        upsert_document(conn, doc)
        removed = delete_document_chunks(conn, doc_id)
        inserted = insert_chunks(conn, rows)

    result.update({"removed": removed, "inserted": inserted})
    if verbose:
        print(f"{doc_id}: replaced {removed} chunks with {inserted}", file=sys.stderr)
    return result


def cli_ingest(
    settings: Settings,
    paths: list[str],
    doc_id: str | None = None,
    title: str | None = None,
    dry_run: bool = False,
) -> int:
    if len(paths) > 1 and doc_id:
        print("error: --doc-id is only valid with a single input file", file=sys.stderr)
        return 2
    results = []
    for p in paths:
        path = Path(p).expanduser()
        if not path.exists():
            print(f"error: file not found: {path}", file=sys.stderr)
            return 1
        results.append(ingest_file(settings, path, doc_id=doc_id, title=title, dry_run=dry_run))
    total = sum(r["chunks"] for r in results)
    print(
        json.dumps(
            {"documents": len(results), "chunks": total, "results": results}, ensure_ascii=False, indent=2
        )
    )
    return 0
