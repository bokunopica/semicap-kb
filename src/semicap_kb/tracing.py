"""LangSmith tracing wiring.

LangGraph/LangChain read tracing settings from the process environment, so this
module maps the `tracing` config section onto those variables — `config.yaml`
(or `SEMICAP_KB__TRACING__*`) is then the single place to configure it:

    tracing:
      langsmith: true
      project: semicap-kb
      api_key: ${LANGSMITH_API_KEY}
      endpoint: https://api.smith.langchain.com

Both the current `LANGSMITH_*` names and the legacy `LANGCHAIN_*` ones are set
(older SDKs only read the latter). Off by default: nothing is sent anywhere
unless `tracing.langsmith` is true or the variables are already exported in the
environment, in which case they win and this module leaves them alone.
"""

from __future__ import annotations

import os
from pathlib import Path

from .config import Settings


def _env_configured() -> bool:
    """True when the environment already sets a tracing flag (any value counts)."""
    return any(k in os.environ for k in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"))


def tracing_active() -> bool:
    for name in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"):
        if os.environ.get(name, "").lower() in {"1", "true", "yes", "on"}:
            return True
    return False


def configure_tracing(settings: Settings) -> dict[str, str]:
    """Export LangSmith env vars from config. Returns what was set ({} if skipped)."""
    if _env_configured():
        return {}  # already configured externally (e.g. LANGSMITH_TRACING=false to mute)
    cfg = settings.tracing
    if not cfg.langsmith:
        return {}

    env: dict[str, str] = {
        "LANGSMITH_TRACING": "true",
        "LANGCHAIN_TRACING_V2": "true",
        "LANGSMITH_PROJECT": cfg.project,
        "LANGCHAIN_PROJECT": cfg.project,
    }
    key = cfg.api_key.get_secret_value()
    if key:
        env["LANGSMITH_API_KEY"] = key
        env["LANGCHAIN_API_KEY"] = key
    if cfg.endpoint:
        env["LANGSMITH_ENDPOINT"] = cfg.endpoint
        env["LANGCHAIN_ENDPOINT"] = cfg.endpoint
    os.environ.update(env)
    return env


def export_failed_traces_dir(settings: Settings) -> Path | None:
    """Where the SDK dumps payloads it could not upload (when configured)."""
    d = os.environ.get("LANGSMITH_FAILED_TRACES_DIR", "").strip()
    return Path(d).expanduser() if d else None
