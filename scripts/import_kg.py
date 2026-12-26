#!/usr/bin/env python3
"""Import a triple json file into the KG tables.

Usage:
    python scripts/import_kg.py triples.json [--no-embeddings] [-c config.yaml]
    semicap-kb kg import triples.json
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from semicap_kb.cli import main  # noqa: E402


if __name__ == "__main__":
    args = ["kg", "import", *sys.argv[1:]]
    raise SystemExit(main(args))
