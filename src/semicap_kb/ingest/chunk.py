"""Rule-based, CPU-only chunking of page-marked markdown.

Five rules (see docs/architecture.md):
  1. split on `<!-- page N -->`; a chunk never crosses a page boundary
  2. heading stack (`#`..`######`) -> section_path; none -> "(未识别章节)"
  3. paragraphs are packed up to `chunk.max_chars`; a heading or a page break
     flushes the buffer; over-long paragraphs are split at sentence ends
  4. an HTML table is one chunk (`block_type=table`); when it has more than
     `chunk.table_rows_per_window` data rows it is cut into windows of that
     many rows, each window repeating the header rows (`table_window`)
  5. identical content (same sha256[:16]) inside one document is kept once
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

from ..config import ChunkCfg

PAGE_RE = re.compile(r"<!--\s*page\s+(\d+)\s*-->")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
TABLE_START_RE = re.compile(r"<table", re.IGNORECASE)
ROW_RE = re.compile(r"<tr[^>]*>(.*?)</tr>", re.IGNORECASE | re.DOTALL)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?;。！？；])\s+")

UNKNOWN_SECTION = "(未识别章节)"
DEFAULT_JOINER = "\n"


@dataclass
class Chunk:
    page: int | None
    section_path: str
    block_type: str
    content: str
    seq: int = 0
    content_hash: str = ""
    meta: dict = field(default_factory=dict)

    def as_row(self) -> dict:
        return {
            "page": self.page,
            "section_path": self.section_path,
            "block_type": self.block_type,
            "content": self.content,
            "seq": self.seq,
            "content_hash": self.content_hash,
            "meta": self.meta,
        }


def content_hash(text: str) -> str:
    norm = re.sub(r"\s+", " ", text).strip()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


# --------------------------------------------------------------------------- #
# page splitting
# --------------------------------------------------------------------------- #
def split_pages(md: str) -> list[tuple[int | None, str]]:
    """Return [(page, body)]; text before the first marker gets page=None."""
    pieces = PAGE_RE.split(md)
    out: list[tuple[int | None, str]] = []
    head = pieces[0]
    if head.strip():
        out.append((None, head))
    for i in range(1, len(pieces), 2):
        out.append((int(pieces[i]), pieces[i + 1]))
    return out


# --------------------------------------------------------------------------- #
# tables
# --------------------------------------------------------------------------- #
def _rebuild_table(header_rows: list[str], data_rows: list[str]) -> str:
    def tr(inner: str) -> str:
        return f"<tr>{inner}</tr>"

    rows = "".join(tr(r) for r in header_rows + data_rows)
    return f'<html><body><table border="1">{rows}</table></body></html>'


def split_table(table_html: str, rows_per_window: int) -> list[tuple[str, str, int]]:
    """Return [(block_type, content, n_rows)] for one table."""
    rows = ROW_RE.findall(table_html)
    if not rows:
        return [("table", table_html.strip(), 0)]

    header_end = 0
    while header_end < len(rows) and (
        "rowspan" in rows[header_end].lower() or "colspan" in rows[header_end].lower()
    ):
        header_end += 1
    if header_end == 0:
        header_end = 1
    header_rows = rows[:header_end]
    data_rows = rows[header_end:]

    if len(data_rows) <= rows_per_window:
        return [("table", table_html.strip(), len(rows))]

    out: list[tuple[str, str, int]] = []
    for start in range(0, len(data_rows), rows_per_window):
        window = data_rows[start : start + rows_per_window]
        out.append(("table_window", _rebuild_table(header_rows, window), len(header_rows) + len(window)))
    return out


# --------------------------------------------------------------------------- #
# paragraph packing
# --------------------------------------------------------------------------- #
def split_long_paragraph(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    sentences = [s for s in SENTENCE_SPLIT_RE.split(text) if s.strip()] or [text]
    pieces: list[str] = []
    cur = ""
    for s in sentences:
        if len(s) > max_chars:
            if cur:
                pieces.append(cur)
                cur = ""
            for i in range(0, len(s), max_chars):
                pieces.append(s[i : i + max_chars])
            continue
        if cur and len(cur) + 1 + len(s) > max_chars:
            pieces.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        pieces.append(cur)
    return pieces


# --------------------------------------------------------------------------- #
# main entry point
# --------------------------------------------------------------------------- #
def chunk_markdown(md: str, cfg: ChunkCfg, doc_id: str = "") -> list[Chunk]:
    max_chars = cfg.max_chars
    window = cfg.table_rows_per_window
    chunks: list[Chunk] = []
    seen_hashes: set[str] = set()
    headings: list[tuple[int, str]] = []  # stack of (level, title)
    seq = 0

    def section_path() -> str:
        return " > ".join(t for _, t in headings) if headings else UNKNOWN_SECTION

    def emit(page: int | None, block_type: str, content: str, meta: dict | None = None) -> None:
        nonlocal seq
        text = content.strip()
        if not text:
            return
        h = content_hash(text)
        if h in seen_hashes:
            return
        seen_hashes.add(h)
        seq += 1
        chunks.append(
            Chunk(
                page=page,
                section_path=section_path(),
                block_type=block_type,
                content=text,
                seq=seq,
                content_hash=h,
                meta=meta or {},
            )
        )

    for page, body in split_pages(md):
        para_lines: list[str] = []
        buf: list[str] = []
        buf_chars = 0

        def flush_para() -> None:
            nonlocal para_lines, buf, buf_chars
            if para_lines:
                text = " ".join(x.strip() for x in para_lines if x.strip())
                para_lines = []
                if not text:
                    return
                for piece in split_long_paragraph(text, max_chars):
                    if buf and buf_chars + 1 + len(piece) > max_chars:
                        flush_buf()
                    buf.append(piece)
                    buf_chars += len(piece) + (1 if len(buf) > 1 else 0)

        def flush_buf() -> None:
            nonlocal buf, buf_chars
            if buf:
                emit(page, "text", DEFAULT_JOINER.join(buf))
                buf = []
                buf_chars = 0

        lines = body.splitlines()
        i = 0
        while i < len(lines):
            line = lines[i]
            stripped = line.strip()

            if not stripped:
                flush_para()
                i += 1
                continue

            m = HEADING_RE.match(stripped)
            if m:
                flush_para()
                flush_buf()
                level = len(m.group(1))
                title = m.group(2).strip()
                while headings and headings[-1][0] >= level:
                    headings.pop()
                headings.append((level, title))
                i += 1
                continue

            if TABLE_START_RE.search(stripped):
                flush_para()
                flush_buf()
                table_lines = [line]
                while "</table>" not in table_lines[-1].lower() and i + 1 < len(lines):
                    i += 1
                    table_lines.append(lines[i])
                table_html = "\n".join(table_lines)
                for block_type, content, n_rows in split_table(table_html, window):
                    emit(page, block_type, content, {"rows": n_rows, "doc": doc_id})
                i += 1
                continue

            para_lines.append(line)
            i += 1

        flush_para()
        flush_buf()

    return chunks


def assign_ids(doc_id: str, chunks: list[Chunk]) -> list[Chunk]:
    """Give every chunk an id `{doc}:p{page}:{seq:03d}` (seq is per document)."""
    for c in chunks:
        page = c.page if c.page is not None else 0
        c.meta = {**c.meta, "chunk_id": f"{doc_id}:p{page}:{c.seq:03d}"}
    return chunks


def chunk_stats(chunks: list[Chunk]) -> dict:
    by_type: dict[str, int] = {}
    for c in chunks:
        by_type[c.block_type] = by_type.get(c.block_type, 0) + 1
    chars = [len(c.content) for c in chunks] or [0]
    return {
        "chunks": len(chunks),
        "by_type": by_type,
        "mean_chars": round(sum(chars) / len(chars), 1),
        "max_chars": max(chars),
        "pages": len({c.page for c in chunks}),
    }
