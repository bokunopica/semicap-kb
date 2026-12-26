"""Pre-retrieval query rewrite (en / exp routing).

The experiment ran en/exp variants offline per question type; at serving time
the type is unknown, so a rule stands in for it:
  * alarm code (`E01`..`E16`) or an equipment model token in the question -> exp
  * everything else -> en
`rewrite.mode`: auto (rule) | off | en | exp | both. LLM failure falls back to
the original question, never to an error.
"""

from __future__ import annotations

import re

from ..providers.llm import LLMClient

SYS = "你在给半导体设备厂的知识库做检索前改写。只输出改写后的那一句，不要解释、不要引号、不要前缀。"
P_EN = "把下面这条中文问题翻译成英文（检索英文手册用）。报警码、型号、单位、开关名一律原样保留。\n问题：{q}"
P_EXP = (
    "把下面这条问题改写成更贴近设备手册英文原文的问法：保留中文，但在关键名词后面用括号补上英文术语"
    "（例如：报警 E02（alarm code E02）的原因（cause））。只输出一句。\n问题：{q}"
)

CODE_RE = re.compile(r"\bE(0[1-9]|1[0-6])\b", re.IGNORECASE)
# UO1200 / QZ-A1502-18 / PCT6000 / QZ- / PCT / Accubath-S ...
MODEL_RE = re.compile(
    r"\b(?:UO\s?\d{4}|QZ(?:-|\s)?[A-Z]?\d{0,4}|PCT\s?\d{4}|[A-Z]{2,4}-?\d{2,4}[A-Z]?)\b",
    re.IGNORECASE,
)


def looks_like_code_or_model(question: str) -> bool:
    return bool(CODE_RE.search(question) or MODEL_RE.search(question))


def decide_mode(question: str, mode: str) -> str | None:
    """Resolve the configured mode into 'en' | 'exp' | 'both' | None (skip)."""
    if mode == "off":
        return None
    if mode in ("en", "exp", "both"):
        return mode
    return "exp" if looks_like_code_or_model(question) else "en"


def _clean(text: str) -> str:
    text = text.strip().strip('"“”').strip()
    return " ".join(text.split())


def _ask(llm: LLMClient, prompt: str) -> str:
    return _clean(llm.chat_soft([{"role": "system", "content": SYS}, {"role": "user", "content": prompt}]))


def rewrite_question(llm: LLMClient | None, question: str, mode: str = "auto") -> dict:
    """Return {'retrieval_query', 'mode_used', 'rewritten', 'failed'}."""
    used = decide_mode(question, mode)
    if used is None or llm is None:
        return {"retrieval_query": question, "mode_used": None, "rewritten": False, "failed": False}

    out: dict = {"mode_used": used, "failed": False, "rewritten": False}
    if used == "en":
        en = _ask(llm, P_EN.format(q=question))
        out["en"] = en
        text = en or question
    elif used == "exp":
        exp = _ask(llm, P_EXP.format(q=question))
        out["exp"] = exp
        text = exp or question
    else:  # both: original + english rendering
        en = _ask(llm, P_EN.format(q=question))
        out["en"] = en
        text = f"{question}\n{en}" if en else question

    out["retrieval_query"] = text
    out["rewritten"] = text != question
    out["failed"] = not text or text == question
    return out
