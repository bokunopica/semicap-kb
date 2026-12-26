"""Configuration.

Precedence (highest first):
  1. explicit constructor kwargs
  2. environment variables  SEMICAP_KB__<SECTION>__<KEY>[__<SUBKEY>]
  3. .env next to the config file (or in cwd)
  4. config.yaml  (path: $SEMICAP_KB_CONFIG, ./config.yaml, ./config.example.yaml)

`${VAR}` inside a yaml value is expanded from the process environment.
Secrets (api_key, dsn password) are masked by `config show`.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit, urlunsplit

import yaml
from pydantic import BaseModel, Field, PrivateAttr, SecretStr, field_validator
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

ENV_PREFIX = "SEMICAP_KB__"
CONFIG_ENV = "SEMICAP_KB_CONFIG"


# --------------------------------------------------------------------------- #
# sections
# --------------------------------------------------------------------------- #
class DatabaseCfg(BaseModel):
    dsn: str = "postgresql://postgres:***@127.0.0.1:5432/semicap_kb"


class LLMCfg(BaseModel):
    base_url: str = "https://api.deepseek.com/v1"
    model: str = "deepseek-v4-flash"
    api_key: SecretStr = SecretStr("")
    temperature: float = 0.0
    max_tokens: int = 1200
    # reasoning models need enough max_tokens or `content` comes back empty;
    # set to "" for providers that reject the field
    reasoning_effort: str = "low"
    timeout_s: int = 120


class EmbeddingCfg(BaseModel):
    base_url: str = "http://127.0.0.1:18812/v1"
    model: str = "Qwen/Qwen3-Embedding-0.6B"
    dims: int = 1024
    api_key: SecretStr = SecretStr("")
    batch_size: int = Field(default=32, ge=1, le=512)

    @field_validator("dims")
    @classmethod
    def _dims_positive(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("embedding.dims must be positive")
        return v


class RerankCfg(BaseModel):
    enabled: bool = True
    base_url: str = "http://127.0.0.1:18812/v1"
    model: str = "Qwen3-Reranker-0.6B"
    api_key: SecretStr = SecretStr("")
    candidates: int = Field(default=64, ge=1)
    threshold: float = Field(default=0.2, ge=0.0, le=1.0)


class RetrievalCfg(BaseModel):
    top_k: int = Field(default=5, ge=1)
    rrf_k: int = Field(default=60, ge=1)
    dense_weight: float = 1.0
    keyword_weight: float = 0.5
    kg_weight: float = 0.5
    dense_min_sim: float = 0.0


class KGCfg(BaseModel):
    enabled: bool = True
    max_triples: int = Field(default=14, ge=1)
    link_mode: Literal["rule", "vector", "both"] = "rule"
    entity_sim_threshold: float = Field(default=0.72, ge=0.0, le=1.0)
    # only inject a neighborhood whose entity is adjacent to an alarm code
    require_code: bool = True


class RewriteCfg(BaseModel):
    mode: Literal["auto", "off", "en", "exp", "both"] = "auto"


class ChunkCfg(BaseModel):
    max_chars: int = Field(default=600, ge=50)
    table_rows_per_window: int = Field(default=12, ge=2)


class CheckpointCfg(BaseModel):
    enabled: bool = False


class TracingCfg(BaseModel):
    """LangSmith tracing. Off by default; see docs/config.md."""

    langsmith: bool = False
    project: str = "semicap-kb"
    api_key: SecretStr = SecretStr("")
    endpoint: str = "https://api.smith.langchain.com"


class MCPCfg(BaseModel):
    transport: Literal["stdio", "http"] = "stdio"
    host: str = "127.0.0.1"
    port: int = Field(default=8766, ge=1, le=65535)
    allow_ingest: bool = False


# --------------------------------------------------------------------------- #
# settings
# --------------------------------------------------------------------------- #
class _YamlFileSource(PydanticBaseSettingsSource):
    """Reads one yaml file; returns {} when the file does not exist."""

    def __init__(
        self, settings_cls: type[BaseSettings], path: Path | None, dotenv: Path | None = None
    ) -> None:
        super().__init__(settings_cls)
        self._path = path
        self._dotenv = dotenv

    def get_field_value(self, field: Any, field_name: str) -> tuple[Any, str, bool]:  # type: ignore[override]
        return None, field_name, False

    def __call__(self) -> dict[str, Any]:
        if self._path is None or not self._path.exists():
            return {}
        data = yaml.safe_load(self._path.read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            raise ValueError(f"{self._path}: top level must be a mapping")
        return _expand_env(data, self._dotenv)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix=ENV_PREFIX,
        env_nested_delimiter="__",
        env_ignore_empty=True,
        extra="ignore",
        case_sensitive=False,
    )

    database: DatabaseCfg = Field(default_factory=DatabaseCfg)
    llm: LLMCfg = Field(default_factory=LLMCfg)
    embedding: EmbeddingCfg = Field(default_factory=EmbeddingCfg)
    rerank: RerankCfg = Field(default_factory=RerankCfg)
    retrieval: RetrievalCfg = Field(default_factory=RetrievalCfg)
    kg: KGCfg = Field(default_factory=KGCfg)
    rewrite: RewriteCfg = Field(default_factory=RewriteCfg)
    chunk: ChunkCfg = Field(default_factory=ChunkCfg)
    checkpoint: CheckpointCfg = Field(default_factory=CheckpointCfg)
    tracing: TracingCfg = Field(default_factory=TracingCfg)
    mcp: MCPCfg = Field(default_factory=MCPCfg)

    _config_path: Path | None = PrivateAttr(default=None)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        yaml_source = _YamlFileSource(settings_cls, _ACTIVE_CONFIG_PATH, _ACTIVE_DOTENV_PATH)
        return (init_settings, env_settings, dotenv_settings, yaml_source, file_secret_settings)

    @property
    def config_path(self) -> Path | None:
        return self._config_path


_ACTIVE_CONFIG_PATH: Path | None = None
_ACTIVE_DOTENV_PATH: Path | None = None


def _dotenv_values(path: Path | None) -> dict[str, str]:
    """Plain KEY=VALUE pairs from a .env file, for ${VAR} expansion only."""
    if path is None or not path.exists():
        return {}
    try:
        from dotenv import dotenv_values
    except ImportError:  # pragma: no cover - python-dotenv ships with pydantic-settings
        return {}
    return {k: v for k, v in dotenv_values(path).items() if v is not None}


def _expand_env(obj: Any, dotenv: Path | None = None) -> Any:
    """Replace `${VAR}` strings: process env wins, .env fills the gaps."""
    if isinstance(obj, dict):
        return {k: _expand_env(v, dotenv) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand_env(v, dotenv) for v in obj]
    if isinstance(obj, str) and obj.startswith("${") and obj.endswith("}"):
        name = obj[2:-1].strip()
        if name in os.environ:
            return os.environ[name]
        return _dotenv_values(dotenv).get(name, "")
    return obj


def find_config_file(explicit: str | os.PathLike[str] | None = None) -> Path | None:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    env = os.environ.get(CONFIG_ENV)
    if env:
        candidates.append(Path(env).expanduser())
    candidates += [
        Path.cwd() / "config.yaml",
        Path.cwd() / "config.example.yaml",
        Path.home() / ".config" / "semicap-kb" / "config.yaml",
    ]
    for c in candidates:
        if c.exists():
            return c.resolve()
    return None


def load_settings(config_file: str | os.PathLike[str] | None = None) -> Settings:
    """Load settings from the first config file found + env overrides."""
    global _ACTIVE_CONFIG_PATH, _ACTIVE_DOTENV_PATH

    path = find_config_file(config_file)
    if config_file and path is None:
        raise FileNotFoundError(f"config file not found: {config_file}")
    if config_file and path is not None and path != Path(config_file).expanduser().resolve():
        raise FileNotFoundError(f"config file not found: {config_file}")

    dotenv = (path.parent / ".env") if path else (Path.cwd() / ".env")
    _ACTIVE_CONFIG_PATH = path
    _ACTIVE_DOTENV_PATH = dotenv if dotenv.exists() else None
    settings = Settings(_env_file=str(dotenv) if dotenv.exists() else None)  # type: ignore[call-arg]
    settings._config_path = path
    return settings


# --------------------------------------------------------------------------- #
# masking helpers (used by `config show`)
# --------------------------------------------------------------------------- #
SECRET_KEYS = {"api_key", "password", "secret", "token"}


def mask_secret(value: str) -> str:
    if not value:
        return "(empty)"
    if len(value) <= 8:
        return "***"
    return f"{value[:3]}***{value[-2:]}"


def mask_dsn(dsn: str) -> str:
    try:
        parts = urlsplit(dsn)
    except ValueError:
        return "***"
    if parts.password is None:
        return dsn
    user = parts.username or ""
    host = parts.hostname or ""
    port = f":{parts.port}" if parts.port else ""
    netloc = f"{user}:***@{host}{port}"
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


def masked_dict(settings: Settings) -> dict[str, Any]:
    """Config as a plain dict with every secret masked."""
    out: dict[str, Any] = {}
    for section, model in settings.model_dump(mode="python").items():
        if isinstance(model, dict):
            row: dict[str, Any] = {}
            for k, v in model.items():
                raw = v.get_secret_value() if isinstance(v, SecretStr) else v
                if k in SECRET_KEYS:
                    row[k] = mask_secret(str(raw or ""))
                elif k == "dsn" and isinstance(raw, str):
                    row[k] = mask_dsn(raw)
                else:
                    row[k] = raw
            out[section] = row
        else:
            out[section] = model
    return out
