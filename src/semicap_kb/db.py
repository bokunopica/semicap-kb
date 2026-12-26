"""Database layer: pool, idempotent schema init, schema/dims guards, row helpers.

Rules (see docs/architecture.md):
  * `db init` is explicit and idempotent — every statement is IF NOT EXISTS,
    nothing is ever dropped or truncated.
  * `schema_version` holds exactly one row (version, dims). A mismatch between
    the stored version and SCHEMA_VERSION, or between the stored dims and
    config.embedding.dims, is a hard error — no silent migration.
"""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from .config import Settings

SCHEMA_VERSION = 1
SCHEMA_SQL_PATH = Path(__file__).with_name("schema.sql")

TABLES = ("documents", "chunks", "kg_entities", "kg_triples")


class SchemaError(RuntimeError):
    """Schema / dims mismatch. Always fatal: we never migrate silently."""


# --------------------------------------------------------------------------- #
# schema text
# --------------------------------------------------------------------------- #
def read_schema() -> tuple[str, int]:
    """Return (sql, declared_dims) from the packaged schema.sql."""
    text = SCHEMA_SQL_PATH.read_text(encoding="utf-8")
    m = re.search(r"^--\s*dims:\s*(\d+)\s*$", text, re.MULTILINE)
    if not m:
        raise SchemaError("schema.sql is missing the `-- dims: N` header line")
    return text, int(m.group(1))


# --------------------------------------------------------------------------- #
# connection helpers
# --------------------------------------------------------------------------- #
def _register(conn: psycopg.Connection) -> None:
    """Register the pgvector adapter; harmless when the extension is absent."""
    cur = conn.execute(
        "select 1 from pg_type t join pg_namespace n on n.oid = t.typnamespace "
        "where t.typname = 'vector' and n.nspname = 'public' limit 1"
    )
    if cur.fetchone() is not None:
        register_vector(conn)


class DB:
    """Thin wrapper around a psycopg connection pool."""

    def __init__(self, settings: Settings, pool_max: int = 8) -> None:
        self.settings = settings
        self.dsn = settings.database.dsn
        self.dims = settings.embedding.dims
        self._pool: ConnectionPool | None = None
        self._pool_max = pool_max

    # -- pool ------------------------------------------------------------- #
    def pool(self) -> ConnectionPool:
        if self._pool is None:
            self._pool = ConnectionPool(
                self.dsn,
                min_size=1,
                max_size=self._pool_max,
                open=True,
                configure=_register,
                kwargs={"autocommit": True},
            )
        return self._pool

    @contextmanager
    def conn(self, row_factory: Any = dict_row) -> Iterator[psycopg.Connection]:
        with self.pool().connection() as c:
            if row_factory is not None:
                c.row_factory = row_factory
            yield c

    def close(self) -> None:
        if self._pool is not None:
            self._pool.close()
            self._pool = None

    def __enter__(self) -> DB:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def connect(settings: Settings) -> psycopg.Connection:
    """Single autocommit connection (for one-off scripts / schema work)."""
    conn = psycopg.connect(settings.database.dsn, autocommit=True, row_factory=dict_row)
    _register(conn)
    return conn


# --------------------------------------------------------------------------- #
# schema version / inspection
# --------------------------------------------------------------------------- #
def table_exists(conn: psycopg.Connection, name: str) -> bool:
    cur = conn.execute("select to_regclass(%s) is not null as ok", (f"public.{name}",))
    return bool(cur.fetchone()["ok"])


def stored_versions(conn: psycopg.Connection) -> list[dict[str, Any]]:
    if not table_exists(conn, "schema_version"):
        return []
    return list(
        conn.execute("select version, dims, applied_at from schema_version order by version").fetchall()
    )


def check_schema(conn: psycopg.Connection, dims: int, require: bool = True) -> dict[str, Any]:
    """Validate that the DB matches this build. Raises SchemaError on mismatch."""
    missing = [t for t in ("schema_version", *TABLES) if not table_exists(conn, t)]
    if missing:
        if require:
            raise SchemaError(
                f"database is not initialised (missing: {', '.join(missing)}). "
                "Run `semicap-kb db init` first."
            )
        return {"initialised": False, "missing": missing}

    rows = stored_versions(conn)
    if not rows:
        if require:
            raise SchemaError("schema_version is empty: run `semicap-kb db init`.")
        return {"initialised": False, "missing": ["schema_version row"]}

    latest = rows[-1]
    if int(latest["version"]) != SCHEMA_VERSION:
        raise SchemaError(
            f"schema version mismatch: database has v{latest['version']}, this build expects "
            f"v{SCHEMA_VERSION}. No automatic migration — follow docs/architecture.md "
            "(Migrations) or re-ingest into a fresh database. Refusing to continue."
        )
    if int(latest["dims"]) != int(dims):
        raise SchemaError(
            f"embedding dims mismatch: database stores dims={latest['dims']}, config says "
            f"embedding.dims={dims}. Refusing to continue — vectors of different widths are "
            "not comparable. Fix config.embedding.dims or use a fresh database."
        )
    return {"initialised": True, "version": int(latest["version"]), "dims": int(latest["dims"])}


def index_names(conn: psycopg.Connection, table: str = "chunks") -> list[str]:
    rows = conn.execute(
        "select indexname from pg_indexes where schemaname = 'public' and tablename = %s order by indexname",
        (table,),
    ).fetchall()
    return [r["indexname"] for r in rows]


def row_count(conn: psycopg.Connection, table: str) -> int:
    if table not in TABLES:
        raise ValueError(f"unknown table: {table}")
    return int(conn.execute(f"select count(*) as n from {table}").fetchone()["n"])  # noqa: S608


# --------------------------------------------------------------------------- #
# row helpers (used by ingest / import_kg)
# --------------------------------------------------------------------------- #
def upsert_document(conn: psycopg.Connection, doc: dict[str, Any]) -> None:
    conn.execute(
        """
        insert into documents (id, title, source, pages, content_hash, meta)
        values (%(id)s, %(title)s, %(source)s, %(pages)s, %(content_hash)s, %(meta)s)
        on conflict (id) do update set
            title = excluded.title,
            source = excluded.source,
            pages = excluded.pages,
            content_hash = excluded.content_hash,
            meta = excluded.meta,
            updated_at = now()
        """,
        {
            "id": doc["id"],
            "title": doc.get("title"),
            "source": doc.get("source"),
            "pages": doc.get("pages"),
            "content_hash": doc.get("content_hash"),
            "meta": json.dumps(doc.get("meta") or {}, ensure_ascii=False),
        },
    )


def delete_document(conn: psycopg.Connection, doc_id: str) -> int:
    """Delete a document and (by cascade) its chunks. Only this doc is touched."""
    cur = conn.execute("delete from documents where id = %s", (doc_id,))
    return int(cur.rowcount or 0)


def delete_document_chunks(conn: psycopg.Connection, doc_id: str) -> int:
    cur = conn.execute("delete from chunks where doc_id = %s", (doc_id,))
    return int(cur.rowcount or 0)


def insert_chunks(conn: psycopg.Connection, rows: list[dict[str, Any]]) -> int:
    """Insert chunk rows (id, doc_id, page, section_path, block_type, seq, content,
    content_hash, acl, meta, embedding). Ids must be unique within the call."""
    if not rows:
        return 0
    sql = """
        insert into chunks (id, doc_id, page, section_path, block_type, seq, content,
                            content_hash, acl, meta, embedding)
        values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    """
    params = [
        (
            r["id"],
            r["doc_id"],
            r.get("page"),
            r.get("section_path"),
            r.get("block_type", "text"),
            r.get("seq", 0),
            r["content"],
            r.get("content_hash"),
            r.get("acl") or ["public"],
            json.dumps(r.get("meta") or {}, ensure_ascii=False),
            r["embedding"],
        )
        for r in rows
    ]
    with conn.cursor() as cur:
        cur.executemany(sql, params)
    return len(params)


# --------------------------------------------------------------------------- #
# CLI commands
# --------------------------------------------------------------------------- #
def cli_db_init(settings: Settings, dry_run: bool = False) -> int:
    sql, schema_dims = read_schema()
    dims = settings.embedding.dims
    if dims != schema_dims:
        print(
            f"error: config embedding.dims={dims} but schema declares dims={schema_dims}.\n"
            f"       vectors would not match — edit schema.sql (`-- dims` header and every "
            f"`vector({schema_dims})` column) or fix the config. Refusing to run.",
            file=sys.stderr,
        )
        return 2

    if dry_run:
        print(sql)
        print(f"-- would apply schema_version={SCHEMA_VERSION} dims={dims}", file=sys.stderr)
        return 0

    with connect(settings) as conn:  # type: ignore[attr-defined]
        before = {t: table_exists(conn, t) for t in ("schema_version", *TABLES)}
        conn.execute(sql)
        rows = stored_versions(conn)
        if not rows:
            conn.execute(
                "insert into schema_version (version, dims) values (%s, %s)",
                (SCHEMA_VERSION, dims),
            )
        check_schema(conn, dims)
        after = {t: table_exists(conn, t) for t in ("schema_version", *TABLES)}
        created = [t for t, ok in after.items() if ok and not before.get(t)]
        counts = {t: row_count(conn, t) for t in TABLES}
        idx = index_names(conn, "chunks")

    print(f"schema_version: v{SCHEMA_VERSION}, dims={dims}")
    print(f"tables created: {', '.join(created) if created else '(none — already present)'}")
    print("row counts: " + ", ".join(f"{k}={v}" for k, v in counts.items()))
    print(f"chunks indexes: {', '.join(idx)}")
    print("db init ok (idempotent)")
    return 0


def cli_db_status(settings: Settings, as_json: bool = False) -> int:
    with connect(settings) as conn:  # type: ignore[attr-defined]
        missing = [t for t in ("schema_version", *TABLES) if not table_exists(conn, t)]
        rows = stored_versions(conn)
        counts = {t: row_count(conn, t) for t in TABLES if t not in missing}
        idx_chunks = index_names(conn, "chunks")
        idx_kg = index_names(conn, "kg_triples")
        payload: dict[str, Any] = {
            "database": conn.execute("select current_database() as db").fetchone()["db"],
            "config": {"schema_version": SCHEMA_VERSION, "embedding_dims": settings.embedding.dims},
            "schema_version": [{"version": r["version"], "dims": r["dims"]} for r in rows],
            "missing_tables": missing,
            "row_counts": counts,
            "indexes": {"chunks": idx_chunks, "kg_triples": idx_kg},
            "ok": not missing and bool(rows),
        }
        if rows:
            try:
                check_schema(conn, settings.embedding.dims)
                payload["compatible"] = True
            except SchemaError as exc:
                payload["compatible"] = False
                payload["error"] = str(exc)

    if as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
        return 0 if payload["ok"] else 1

    print(f"database: {payload['database']}")
    if payload["missing_tables"]:
        print(f"NOT initialised — missing: {', '.join(payload['missing_tables'])} (run `semicap-kb db init`)")
        return 1
    sv = payload["schema_version"][-1]
    print(f"schema_version: v{sv['version']}, dims={sv['dims']} (config dims={settings.embedding.dims})")
    print("rows: " + ", ".join(f"{k}={v}" for k, v in payload["row_counts"].items()))
    print(f"chunks indexes: {', '.join(idx_chunks)}")
    print(f"kg_triples indexes: {', '.join(idx_kg)}")
    if not payload.get("compatible", False):
        print(f"INCOMPATIBLE: {payload.get('error')}", file=sys.stderr)
        return 2
    print("ok")
    return 0


def list_documents(settings: Settings) -> list[dict[str, Any]]:
    with connect(settings) as conn:
        check_schema(conn, settings.embedding.dims)
        return [
            dict(r)
            for r in conn.execute(
                """
                select d.id, d.title, d.pages, d.source, d.created_at, count(c.id) as chunks
                from documents d left join chunks c on c.doc_id = d.id
                group by d.id, d.title, d.pages, d.source, d.created_at order by d.id
                """
            ).fetchall()
        ]


def collect_stats(settings: Settings) -> dict[str, Any]:
    with connect(settings) as conn:
        check_schema(conn, settings.embedding.dims)
        counts = {
            "documents": row_count(conn, "documents"),
            "chunks": row_count(conn, "chunks"),
            "kg_entities": row_count(conn, "kg_entities"),
            "kg_triples": row_count(conn, "kg_triples"),
        }
        by_type = {
            r["block_type"]: r["n"]
            for r in conn.execute(
                "select block_type, count(*) as n from chunks group by block_type order by n desc"
            ).fetchall()
        }
        docs = [
            dict(r)
            for r in conn.execute(
                """
                select d.id, d.title, d.pages, count(c.id) as chunks
                from documents d left join chunks c on c.doc_id = d.id
                group by d.id, d.title, d.pages order by d.id
                """
            ).fetchall()
        ]
    return {
        "counts": counts,
        "chunks_by_block_type": by_type,
        "embedding": {
            "model": settings.embedding.model,
            "dims": settings.embedding.dims,
            "base_url": settings.embedding.base_url,
        },
        "documents": docs,
    }


def cli_stats(settings: Settings, as_json: bool = False) -> int:
    payload = collect_stats(settings)
    by_type = payload["chunks_by_block_type"]
    docs = payload["documents"]
    if as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
        return 0
    print("counts: " + ", ".join(f"{k}={v}" for k, v in payload["counts"].items()))
    print("chunk types: " + ", ".join(f"{k}={v}" for k, v in by_type.items()))
    print(f"embedding: {payload['embedding']['model']} dims={payload['embedding']['dims']}")
    for d in docs:
        print(f"  {d['id']}: pages={d['pages']} chunks={d['chunks']} title={d['title']}")
    return 0
