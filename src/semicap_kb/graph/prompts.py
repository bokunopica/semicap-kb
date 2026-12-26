"""Prompt text for the generate node (verbatim from the RAGFlow chat config used
in the experiment — do not paraphrase: the citation/refusal rules are the
contract)."""

from __future__ import annotations

from typing import Any

SYSTEM_PROMPT = (
    "你是半导体清洗设备厂的知识库助手，只能根据【知识库】里的内容回答。\n"
    "规则：1) 用中文回答，关键数值、报警码、型号、单位必须与原文一致；"
    "2) 每个关键结论后面标注引用编号，如 [ID:0]；"
    "3) 知识库里找不到依据时，直接回答「手册里没有找到相关内容」，不要猜测、不要编造；"
    "4) 不要输出任何与问题无关的套话。\n"
    "\n"
    "知识库：\n"
    "{knowledge}"
)


def format_context(index: int, ctx: dict[str, Any]) -> str:
    """One knowledge entry: `[ID:n] (doc p.page · section)\\n<content>`."""
    doc = ctx.get("doc_id")
    page = ctx.get("page")
    section = ctx.get("section_path") or ""
    if doc:
        where = f"{doc} p.{page} · {section}" if page is not None else f"{doc} · {section}"
    else:
        where = f"KG · {section}" if section else "KG"
    return f"[ID:{index}] ({where})\n{ctx.get('content', '')}"


def format_knowledge(contexts: list[dict[str, Any]]) -> str:
    if not contexts:
        return "(空)"
    return "\n\n".join(format_context(i, c) for i, c in enumerate(contexts))


def build_citations(contexts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cites = []
    for i, c in enumerate(contexts):
        cites.append(
            {
                "n": i,
                "chunk_id": c.get("id"),
                "doc": c.get("doc_id"),
                "page": c.get("page"),
                "section_path": c.get("section_path"),
                "score": c.get("score"),
            }
        )
    return cites
