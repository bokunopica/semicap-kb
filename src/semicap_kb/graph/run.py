"""Run the graph for one question: `ask()` and the `ask` CLI command."""

from __future__ import annotations

import json
import sys
import time
import uuid
from typing import Any

from ..config import Settings
from ..tracing import configure_tracing
from .build import build_graph


def ask(
    settings: Settings,
    question: str,
    mode: str = "full",
    groups: list[str] | None = None,
    thread_id: str | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    configure_tracing(settings)
    built = build_graph(settings)
    try:
        init: dict[str, Any] = {
            "question": question,
            "mode": mode,
            "acl": ["public", *(groups or [])],
            "attempts": 0,
            "trace": [],
        }
        out = built.graph.invoke(
            init,
            config={
                "configurable": {"thread_id": thread_id or f"ask-{uuid.uuid4().hex[:12]}"},
                "recursion_limit": 40,
            },
        )
    finally:
        built.close()

    return {
        "question": question,
        "answer": out.get("answer", ""),
        "refused": bool(out.get("refused", False)),
        "citations": out.get("citations", []),
        "rewritten": out.get("rewritten", question),
        "rewrite_mode": out.get("rewrite_mode"),
        "attempts": int(out.get("attempts") or 0),
        "mode": out.get("mode", mode),
        "contexts": [
            {"id": c.get("id"), "doc": c.get("doc_id"), "page": c.get("page"), "score": c.get("score")}
            for c in (out.get("contexts") or [])
        ],
        "trace": out.get("trace", []),
        "ms": round((time.time() - t0) * 1000),
    }


def cli_ask(settings: Settings, question: str, mode: str = "full", as_json: bool = False) -> int:
    result = ask(settings, question, mode=mode)
    if as_json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    print(f"Q: {result['question']}")
    if result["rewrite_mode"]:
        print(f"rewrite [{result['rewrite_mode']}]: {result['rewritten']}")
    print(f"attempts: {result['attempts']}  refused: {result['refused']}  {result['ms']}ms")
    print(f"\nA: {result['answer']}")
    if result["citations"]:
        print("\ncitations:")
        for c in result["citations"]:
            section = (c["section_path"] or "")[:70]
            print(f"  [ID:{c['n']}] {c['chunk_id']} | {c['doc']} p.{c['page']} | {section}")
    steps = " -> ".join(t.get("node", "?") for t in result["trace"])
    print(f"\nsteps: {steps}")
    if result["refused"]:
        print("(refused)", file=sys.stderr)
    return 0
