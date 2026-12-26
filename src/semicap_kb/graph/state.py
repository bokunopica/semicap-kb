"""Graph state: plain dicts for hits so the state stays JSON-serialisable."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


class KBState(TypedDict, total=False):
    # input
    question: str
    mode: str  # full | simple
    acl: list[str]

    # rewrite
    rewrite_mode: str | None
    rewritten: str

    # retrieval
    dense_hits: list[dict[str, Any]]
    keyword_hits: list[dict[str, Any]]
    kg_hits: list[dict[str, Any]]
    fused: list[dict[str, Any]]
    reranked: list[dict[str, Any]]
    contexts: list[dict[str, Any]]

    # generation
    answer: str
    citations: list[dict[str, Any]]
    refused: bool
    valid: bool
    attempts: int

    # observability: every node appends one record
    trace: Annotated[list[dict[str, Any]], operator.add]
