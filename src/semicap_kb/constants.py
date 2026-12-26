"""Shared retrieval constants and helpers."""

from __future__ import annotations

# Answer used whenever the KB has no grounding — the only refusal string.
REFUSAL_TEXT = "手册里没有找到相关内容。"

CITATION_RE = r"\[ID:(\d+)\]"
