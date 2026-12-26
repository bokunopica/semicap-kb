"""OpenAI-compatible chat completions client (sync, retried)."""

from __future__ import annotations

import sys
import time
from typing import Any

import httpx
from langsmith import traceable

from ..config import LLMCfg


class LLMError(RuntimeError):
    pass


def _strip_self(inputs: dict) -> dict:
    """Keep `self` (and its config/secret) out of the recorded trace inputs."""
    return {k: v for k, v in inputs.items() if k != "self"}


class LLMClient:
    def __init__(self, cfg: LLMCfg, retries: int = 3) -> None:
        self.cfg = cfg
        self.retries = retries
        self._client = httpx.Client(timeout=cfg.timeout_s, trust_env=False)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> LLMClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @traceable(name="llm.chat", run_type="llm", process_inputs=_strip_self)
    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        url = self.cfg.base_url.rstrip("/") + "/chat/completions"
        body: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": messages,
            "temperature": self.cfg.temperature if temperature is None else temperature,
            "max_tokens": self.cfg.max_tokens if max_tokens is None else max_tokens,
        }
        if self.cfg.reasoning_effort:
            body["reasoning_effort"] = self.cfg.reasoning_effort
        key = self.cfg.api_key.get_secret_value()
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"

        last: Exception | None = None
        for attempt in range(1, self.retries + 1):
            try:
                resp = self._client.post(url, json=body, headers=headers)
                if resp.status_code >= 500 or resp.status_code == 429:
                    raise httpx.HTTPStatusError(
                        f"{resp.status_code}: {resp.text[:200]}", request=resp.request, response=resp
                    )
                if resp.status_code >= 400:
                    raise LLMError(f"LLM HTTP {resp.status_code}: {resp.text[:300]}")
                data = resp.json()
                msg = data["choices"][0]["message"]
                return (msg.get("content") or "").strip()
            except (httpx.HTTPError, httpx.HTTPStatusError, LLMError, KeyError, IndexError) as exc:
                last = exc
                if attempt < self.retries:
                    time.sleep(1.5 * attempt)
        raise LLMError(f"chat completion failed after {self.retries} attempts: {last}")

    def chat_soft(self, messages: list[dict[str, str]], fallback: str = "", **kw: Any) -> str:
        """Like chat(), but returns `fallback` instead of raising."""
        try:
            out = self.chat(messages, **kw)
            return out or fallback
        except LLMError as exc:
            print(f"warning: {exc}", file=sys.stderr)
            return fallback
