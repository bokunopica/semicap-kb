"""Assemble PP-StructureV3 json into markdown with `<!-- page N -->` markers.

Same logic as the experiment's make_pp_md.py (kept here so the pipeline is
self-contained): one section per page, page marker first, PP's own
`<div style="text-align: center;">` wrappers stripped.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

DIV_OPEN = re.compile(r"<div[^>]*>")
DIV_CLOSE = re.compile(r"</div>")


def clean(md: str) -> str:
    md = DIV_OPEN.sub("", md or "")
    md = DIV_CLOSE.sub("", md)
    md = re.sub(r"\n{3,}", "\n\n", md)
    return md.strip()


def pages_to_markdown(doc: dict) -> str:
    """doc: {"pages": [{"page": 1, "markdown": "..."}, ...]}"""
    parts = []
    for pg in doc["pages"]:
        body = clean(pg.get("markdown") or "")
        parts.append(f"<!-- page {pg['page']} -->\n\n{body}")
    return "\n\n".join(parts) + "\n"


def convert(src: Path, out_dir: Path) -> Path:
    doc = json.loads(src.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{src.stem}.md"
    out.write_text(pages_to_markdown(doc), encoding="utf-8")
    n_tables = sum(len(p.get("tables") or []) for p in doc["pages"])
    print(f"{src.stem}: pages={len(doc['pages'])} tables={n_tables} -> {out}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="PP-StructureV3 json -> page-marked markdown")
    ap.add_argument("inputs", nargs="+", help="pp_*.json files")
    ap.add_argument("-o", "--out-dir", required=True)
    args = ap.parse_args(argv)
    for p in args.inputs:
        convert(Path(p), Path(args.out_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
