"""Shared retrieval data structure."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Hit:
    """One candidate passage, from any route."""

    id: str
    content: str
    score: float = 0.0
    source: str = "dense"  # dense | keyword | kg
    doc_id: str | None = None
    page: int | None = None
    section_path: str | None = None
    block_type: str | None = None
    scores: dict[str, Any] = field(default_factory=dict)  # per-route raw scores

    def brief(self, n: int = 160) -> str:
        one = " ".join(self.content.split())
        return one[:n]

    def loc(self) -> str:
        bits = [b for b in [self.doc_id, f"p.{self.page}" if self.page is not None else None] if b]
        return " ".join(bits)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "doc_id": self.doc_id,
            "page": self.page,
            "section_path": self.section_path,
            "block_type": self.block_type,
            "score": self.score,
            "source": self.source,
            "scores": self.scores,
            "content": self.content,
        }
