"""OpenAI-compatible embedding client (batched, retried, order-preserving)."""

from __future__ import annotations

import sys
import time
from collections.abc import Sequence

import httpx
from langsmith import traceable

from ..config import EmbeddingCfg


class EmbeddingError(RuntimeError):
    pass


def _strip_self(inputs: dict) -> dict:
    return {k: v for k, v in inputs.items() if k != "self"}


class EmbeddingClient:
    """Calls `POST {base_url}/embeddings` and returns vectors in input order."""

    def __init__(self, cfg: EmbeddingCfg, timeout_s: float = 120.0, retries: int = 3) -> None:
        self.cfg = cfg
        self.dims = cfg.dims
        self.retries = retries
        self._client = httpx.Client(timeout=timeout_s, trust_env=False)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> EmbeddingClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- low level ---------------------------------------------------------- #
    def _post(self, batch: list[str]) -> list[list[float]]:
        url = self.cfg.base_url.rstrip("/") + "/embeddings"
        payload: dict[str, object] = {"model": self.cfg.model, "input": batch}
        key = self.cfg.api_key.get_secret_value()
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"

        last: Exception | None = None
        for attempt in range(1, self.retries + 1):
            try:
                resp = self._client.post(url, json=payload, headers=headers)
                if resp.status_code >= 500 or resp.status_code == 429:
                    raise httpx.HTTPStatusError(
                        f"{resp.status_code}: {resp.text[:200]}", request=resp.request, response=resp
                    )
                resp.raise_for_status()
                data = resp.json()["data"]
                data = sorted(data, key=lambda d: d.get("index", 0))
                vectors = [d["embedding"] for d in data]
                if len(vectors) != len(batch):
                    raise EmbeddingError(f"expected {len(batch)} vectors, got {len(vectors)}")
                for v in vectors:
                    if len(v) != self.dims:
                        raise EmbeddingError(
                            f"embedding dims mismatch: server returned {len(v)}, config says {self.dims}"
                        )
                return vectors
            except (httpx.HTTPError, httpx.HTTPStatusError, KeyError, EmbeddingError) as exc:
                last = exc
                if attempt < self.retries:
                    time.sleep(1.5 * attempt)
        raise EmbeddingError(f"embeddings failed after {self.retries} attempts: {last}")

    # -- public ------------------------------------------------------------- #
    @traceable(name="embed", run_type="chain", process_inputs=_strip_self)
    def embed(
        self, texts: Sequence[str], batch_size: int | None = None, progress: bool = False
    ) -> list[list[float]]:
        if not texts:
            return []
        bs = batch_size or self.cfg.batch_size
        out: list[list[float]] = []
        total = len(texts)
        for start in range(0, total, bs):
            batch = list(texts[start : start + bs])
            out.extend(self._post(batch))
            if progress:
                print(f"  embedded {min(start + bs, total)}/{total}", file=sys.stderr)
        return out

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text])[0]
