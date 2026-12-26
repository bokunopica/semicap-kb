"""Command line entry point: `semicap-kb ...`."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

import yaml

from . import __version__
from .config import load_settings, masked_dict
from .db import SchemaError


def _cmd_config_show(args: argparse.Namespace) -> int:
    settings = load_settings(args.config)
    payload: dict[str, Any] = {
        "config_file": str(settings.config_path) if settings.config_path else None,
        "settings": masked_dict(settings),
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    print(f"# config file: {payload['config_file'] or '(none found, using defaults)'}")
    print(yaml.safe_dump(payload["settings"], allow_unicode=True, sort_keys=False))
    return 0


def _cmd_db_init(args: argparse.Namespace) -> int:
    from .db import cli_db_init

    return cli_db_init(load_settings(args.config), dry_run=args.dry_run)


def _cmd_db_status(args: argparse.Namespace) -> int:
    from .db import cli_db_status

    return cli_db_status(load_settings(args.config), as_json=args.json)


def _cmd_ingest(args: argparse.Namespace) -> int:
    from .ingest.pipeline import cli_ingest

    return cli_ingest(
        load_settings(args.config),
        args.paths,
        doc_id=args.doc_id,
        title=args.title,
        dry_run=args.dry_run,
    )


def _cmd_search(args: argparse.Namespace) -> int:
    from .retrieval.search import cli_search

    return cli_search(
        load_settings(args.config),
        args.query,
        top_k=args.top_k,
        mode=args.mode,
        as_json=args.json,
        rewrite_mode=args.rewrite,
        use_rerank=False if args.no_rerank else None,
    )


def _cmd_ask(args: argparse.Namespace) -> int:
    from .graph.run import cli_ask

    return cli_ask(
        load_settings(args.config),
        args.question,
        mode=args.mode,
        as_json=args.json,
    )


def _cmd_stats(args: argparse.Namespace) -> int:
    from .db import cli_stats

    return cli_stats(load_settings(args.config), as_json=args.json)


def _cmd_kg_import(args: argparse.Namespace) -> int:
    from .kg.import_kg import cli_import_kg

    return cli_import_kg(load_settings(args.config), args.path, no_embeddings=args.no_embeddings)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="semicap-kb",
        description="Hybrid retrieval KB over equipment manuals (pgvector + LangGraph + MCP).",
    )
    parser.add_argument("--version", action="version", version=f"semicap-kb {__version__}")
    parser.add_argument("-c", "--config", default=None, help="path to config.yaml (default: ./config.yaml)")
    sub = parser.add_subparsers(dest="command", required=True)

    # config
    p_config = sub.add_parser("config", help="inspect configuration")
    sub_config = p_config.add_subparsers(dest="config_cmd", required=True)
    p_show = sub_config.add_parser("show", help="print effective config (secrets masked)")
    p_show.add_argument("--json", action="store_true")
    p_show.set_defaults(func=_cmd_config_show)

    # db
    p_db = sub.add_parser("db", help="database schema management")
    sub_db = p_db.add_subparsers(dest="db_cmd", required=True)
    p_init = sub_db.add_parser("init", help="create tables/indexes if missing (idempotent)")
    p_init.add_argument("--dry-run", action="store_true", help="print the SQL that would run")
    p_init.set_defaults(func=_cmd_db_init)
    p_status = sub_db.add_parser("status", help="show schema version, tables and row counts")
    p_status.add_argument("--json", action="store_true")
    p_status.set_defaults(func=_cmd_db_status)

    # ingest
    p_ingest = sub.add_parser("ingest", help="chunk markdown (with <!-- page N -->) and upsert into the KB")
    p_ingest.add_argument("paths", nargs="+", help="markdown file(s)")
    p_ingest.add_argument("--doc-id", default=None, help="document id (default: file stem)")
    p_ingest.add_argument("--title", default=None)
    p_ingest.add_argument("--dry-run", action="store_true", help="chunk only, print stats, no DB writes")
    p_ingest.set_defaults(func=_cmd_ingest)

    # search
    p_search = sub.add_parser("search", help="retrieve without calling the LLM")
    p_search.add_argument("query")
    p_search.add_argument("--top-k", type=int, default=None)
    p_search.add_argument("--mode", choices=["full", "simple"], default="full")
    p_search.add_argument(
        "--rewrite",
        choices=["auto", "off", "en", "exp", "both"],
        default=None,
        help="override rewrite.mode",
    )
    p_search.add_argument("--no-rerank", action="store_true", help="skip rerank (RRF order only)")
    p_search.add_argument("--json", action="store_true")
    p_search.set_defaults(func=_cmd_search)

    # ask
    p_ask = sub.add_parser("ask", help="ask a question (retrieve + rerank + generate)")
    p_ask.add_argument("question")
    p_ask.add_argument("--mode", choices=["full", "simple"], default="full")
    p_ask.add_argument("--json", action="store_true")
    p_ask.set_defaults(func=_cmd_ask)

    # stats
    p_stats = sub.add_parser("stats", help="KB counts and model info")
    p_stats.add_argument("--json", action="store_true")
    p_stats.set_defaults(func=_cmd_stats)

    # kg
    p_kg = sub.add_parser("kg", help="knowledge-graph tables")
    sub_kg = p_kg.add_subparsers(dest="kg_cmd", required=True)
    p_kg_import = sub_kg.add_parser("import", help="load triples.json into kg_entities / kg_triples")
    p_kg_import.add_argument("path")
    p_kg_import.add_argument("--no-embeddings", action="store_true", help="skip entity embeddings")
    p_kg_import.set_defaults(func=_cmd_kg_import)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except SchemaError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
