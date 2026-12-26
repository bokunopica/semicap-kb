from pathlib import Path

from semicap_kb.config import ChunkCfg
from semicap_kb.ingest.chunk import (
    assign_ids,
    chunk_markdown,
    chunk_stats,
    content_hash,
    split_pages,
    split_table,
)

SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "sample.md"
CFG = ChunkCfg(max_chars=600, table_rows_per_window=12)


def sample_chunks():
    return chunk_markdown(SAMPLE.read_text(encoding="utf-8"), CFG, doc_id="sample")


def test_sample_shape():
    chunks = sample_chunks()
    stats = chunk_stats(chunks)
    assert stats["chunks"] == 9
    assert stats["by_type"] == {"text": 7, "table_window": 2}
    assert stats["pages"] == 5
    assert [c.page for c in chunks] == sorted(c.page for c in chunks)


def test_table_windows_repeat_header():
    chunks = [c for c in sample_chunks() if c.block_type == "table_window"]
    assert len(chunks) == 2
    for c in chunks:
        assert c.content.count("<tr>") <= 13  # header + at most 12 data rows
        assert "<td>Message</td><td>Meaning</td>" in c.content
    # 19 data rows -> 12 + 7, and rows are not duplicated across windows
    assert chunks[0].content.count("<tr>") == 13
    assert chunks[1].content.count("<tr>") == 8


def test_section_path_from_heading_stack():
    chunks = sample_chunks()
    e01 = next(c for c in chunks if "Alarm E01" in c.section_path)
    assert e01.section_path.endswith("3.1 Alarm E01 — RAM Check Failed")
    assert "3. Alarm Codes" in e01.section_path


def test_chunks_never_cross_pages():
    chunks = sample_chunks()
    assert all(c.page is not None for c in chunks)
    # page 1 text must not contain page 2 or 3 content
    p1 = [c for c in chunks if c.page == 1]
    assert p1 and all("Safety" not in c.content for c in p1)


def test_duplicate_content_dropped():
    md = "<!-- page 1 -->\n\nsame paragraph here\n\nsame paragraph here\n"
    chunks = chunk_markdown(md, CFG)
    assert len(chunks) == 1
    assert chunks[0].block_type == "text"


def test_unknown_section_placeholder():
    md = "<!-- page 1 -->\n\nno headings at all\n"
    chunks = chunk_markdown(md, CFG)
    assert chunks[0].section_path == "(未识别章节)"


def test_long_paragraph_split_at_sentence():
    sentence = "This is a sentence that keeps going for a while. "
    md = "<!-- page 1 -->\n\n## H\n\n" + sentence * 30 + "\n"
    chunks = chunk_markdown(md, ChunkCfg(max_chars=200, table_rows_per_window=12))
    assert len(chunks) > 1
    assert all(len(c.content) <= 200 for c in chunks)
    assert all(c.content.rstrip().endswith(".") for c in chunks)


def test_table_smaller_than_window_is_one_chunk():
    rows = "".join(f"<tr><td>r{i}</td><td>v{i}</td></tr>" for i in range(5))
    html = f'<html><body><table border="1"><tr><td>k</td><td>v</td></tr>{rows}</table></body></html>'
    out = split_table(html, 12)
    assert len(out) == 1
    assert out[0][0] == "table"


def test_assign_ids_unique_and_stable():
    chunks = assign_ids("sample", sample_chunks())
    ids = [c.meta["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids)) == 9
    assert ids[0] == "sample:p1:001"
    again = assign_ids("sample", chunk_markdown(SAMPLE.read_text(encoding="utf-8"), CFG))
    assert [c.meta["chunk_id"] for c in again] == ids


def test_split_pages_and_hash():
    pages = split_pages("preface\n<!-- page 2 -->\nbody\n<!-- page 3 -->\nmore")
    assert pages[0][0] is None
    assert [p for p, _ in pages[1:]] == [2, 3]
    assert content_hash("a  b\n") == content_hash("a b")
