"""Assemble the LangGraph state machine.

    route -> rewrite -> [dense ∥ keyword ∥ kg] -> rrf_fuse -> rerank -> filter
          -> (no contexts -> refuse) -> generate -> validate
          -> (valid -> END | attempts<2 -> generate | else -> refuse)

Checkpointer: MemorySaver by default; with `checkpoint.enabled: true` the
Postgres saver is used (`setup()` is IF NOT EXISTS, safe to call repeatedly).
"""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from ..config import Settings
from ..db import DB
from .nodes import Nodes
from .state import KBState


class BuiltGraph:
    """The compiled graph plus the resources it owns."""

    def __init__(self, graph: Any, db: DB, saver_conn: Any = None) -> None:
        self.graph = graph
        self.db = db
        self._saver_conn = saver_conn

    def close(self) -> None:
        self.db.close()
        if self._saver_conn is not None:
            try:
                self._saver_conn.close()
            except Exception:  # pragma: no cover - best effort
                pass
            self._saver_conn = None


def make_checkpointer(settings: Settings) -> tuple[Any, Any]:
    """Return (checkpointer, connection_to_close)."""
    if not settings.checkpoint.enabled:
        return MemorySaver(), None
    import psycopg
    from langgraph.checkpoint.postgres import PostgresSaver

    conn = psycopg.connect(
        settings.database.dsn,
        autocommit=True,
        prepare_threshold=0,
        row_factory=psycopg.rows.dict_row,
    )
    saver = PostgresSaver(conn)
    saver.setup()
    return saver, conn


def _after_rewrite(state: KBState) -> list[str]:
    """full: fan out to all three routes. simple: dense only."""
    if (state.get("mode") or "full") == "full":
        return ["dense", "keyword", "kg"]
    return ["dense"]


def _after_dense(state: KBState) -> str:
    return "rrf_fuse" if state.get("mode") == "full" else "generate"


def _after_filter(state: KBState) -> str:
    return "generate" if state.get("contexts") else "refuse"


def _after_validate(state: KBState) -> str:
    if state.get("valid"):
        return END
    return "generate" if int(state.get("attempts") or 0) < 2 else "refuse"


def build_graph(settings: Settings, checkpointer: Any = None) -> BuiltGraph:
    db = DB(settings)
    nodes = Nodes(settings, db)
    saver_conn = None
    if checkpointer is None:
        checkpointer, saver_conn = make_checkpointer(settings)

    g = StateGraph(KBState)
    g.add_node("route", nodes.route)
    g.add_node("rewrite", nodes.rewrite)
    g.add_node("dense", nodes.dense)
    g.add_node("keyword", nodes.keyword)
    g.add_node("kg", nodes.kg)
    g.add_node("rrf_fuse", nodes.rrf_fuse)
    g.add_node("rerank", nodes.rerank)
    g.add_node("filter", nodes.filter)
    g.add_node("generate", nodes.generate)
    g.add_node("validate", nodes.validate)
    g.add_node("refuse", nodes.refuse)

    g.add_edge(START, "route")
    g.add_edge("route", "rewrite")
    g.add_conditional_edges("rewrite", _after_rewrite, ["dense", "keyword", "kg"])
    g.add_conditional_edges("dense", _after_dense, {"rrf_fuse": "rrf_fuse", "generate": "generate"})
    g.add_edge("keyword", "rrf_fuse")
    g.add_edge("kg", "rrf_fuse")
    g.add_edge("rrf_fuse", "rerank")
    g.add_edge("rerank", "filter")
    g.add_conditional_edges("filter", _after_filter, {"generate": "generate", "refuse": "refuse"})
    g.add_edge("generate", "validate")
    g.add_conditional_edges(
        "validate",
        _after_validate,
        {END: END, "generate": "generate", "refuse": "refuse"},
    )
    g.add_edge("refuse", END)

    compiled = g.compile(checkpointer=checkpointer)
    return BuiltGraph(compiled, db, saver_conn)
