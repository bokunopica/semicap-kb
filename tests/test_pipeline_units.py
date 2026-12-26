from semicap_kb.graph.prompts import SYSTEM_PROMPT, build_citations, format_context, format_knowledge
from semicap_kb.retrieval.fusion import content_key
from semicap_kb.retrieval.kg import REL_CN, render_block
from semicap_kb.retrieval.rewrite import decide_mode, looks_like_code_or_model


def test_prompt_keeps_citation_and_refusal_rules():
    assert "{knowledge}" in SYSTEM_PROMPT
    assert "手册里没有找到相关内容" in SYSTEM_PROMPT
    assert "[ID:0]" in SYSTEM_PROMPT


def test_format_knowledge_and_citations():
    ctx = [
        {
            "id": "doc:p1:001",
            "doc_id": "doc",
            "page": 1,
            "section_path": "A > B",
            "content": "alpha",
            "score": 0.9,
        },
        {"id": "kg:E01", "doc_id": None, "page": None, "section_path": "KG 邻域: E01", "content": "beta"},
    ]
    text = format_knowledge(ctx)
    assert text.split("\n")[0] == "[ID:0] (doc p.1 · A > B)"
    assert "[ID:1] (KG · KG 邻域: E01)" in text
    assert format_context(0, ctx[0]).endswith("alpha")
    cites = build_citations(ctx)
    assert cites[0] == {
        "n": 0,
        "chunk_id": "doc:p1:001",
        "doc": "doc",
        "page": 1,
        "section_path": "A > B",
        "score": 0.9,
    }
    assert cites[1]["doc"] is None and cites[1]["n"] == 1


def test_kg_render_block_format():
    triples = [
        {
            "head": "E01",
            "rel": "CAUSE",
            "tail": "System RAM error",
            "doc": "uo1200",
            "page": 60,
            "evidence": "x" * 200,
        },
        {
            "head": "E01",
            "rel": "FIX",
            "tail": "Replace the board",
            "doc": "uo1200",
            "page": 60,
            "evidence": "ev",
        },
    ]
    text = render_block("E01", triples)
    lines = text.split("\n")
    assert lines[0] == "实体 E01 的 KG 邻域："
    assert "E01 —CAUSE(原因)→ System RAM error  [uo1200 p.60] 证据: " in lines[1]
    assert len(lines[1].split("证据: ")[1]) == 120  # evidence clipped
    assert REL_CN["FIX"] == "处置"
    assert "UNKNOWNREL(UNKNOWNREL)" in render_block(
        "x", [{"head": "a", "rel": "UNKNOWNREL", "tail": "b", "doc": "d", "page": 1, "evidence": ""}]
    )


def test_rewrite_routing_rules():
    assert looks_like_code_or_model("UO1200 报警 E01 的原因是什么？") is True
    assert looks_like_code_or_model("QZ-A1502-18 的尺寸是多少") is True
    assert looks_like_code_or_model("PCT6000 的加热器类型") is True
    assert looks_like_code_or_model("进入预设设置后，面板上的通道号开始闪") is False
    assert decide_mode("UO1200 报警 E01 的原因", "auto") == "exp"
    assert decide_mode("进入预设设置后应该按哪两个键", "auto") == "en"
    assert decide_mode("anything", "off") is None
    assert decide_mode("anything", "both") == "both"


def test_content_key_normalises_whitespace():
    assert content_key("a  b\nc") == content_key("a b c")
    assert content_key("a b") != content_key("a b c")
