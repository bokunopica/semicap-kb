import pytest
from pydantic import ValidationError

from semicap_kb.config import (
    EmbeddingCfg,
    RerankCfg,
    Settings,
    load_settings,
    mask_dsn,
    mask_secret,
    masked_dict,
)


def test_defaults():
    s = Settings()
    assert s.embedding.dims == 1024
    assert s.retrieval.top_k == 5
    assert s.retrieval.rrf_k == 60
    assert s.rerank.threshold == 0.2
    assert s.kg.link_mode == "rule"
    assert s.rewrite.mode == "auto"
    assert s.mcp.port == 8766
    assert s.checkpoint.enabled is False


def test_env_override(monkeypatch):
    monkeypatch.setenv("SEMICAP_KB__LLM__MODEL", "some-model")
    monkeypatch.setenv("SEMICAP_KB__RERANK__ENABLED", "false")
    monkeypatch.setenv("SEMICAP_KB__RETRIEVAL__TOP_K", "9")
    s = Settings()
    assert s.llm.model == "some-model"
    assert s.rerank.enabled is False
    assert s.retrieval.top_k == 9


def test_yaml_config_with_env_expansion_and_env_precedence(tmp_path, monkeypatch):
    (tmp_path / "config.yaml").write_text(
        "llm:\n  model: from-yaml\n  api_key: ${MY_TEST_KEY}\nembedding:\n  dims: 1024\n",
        encoding="utf-8",
    )
    (tmp_path / ".env").write_text("MY_TEST_KEY=from-dotenv\n", encoding="utf-8")
    monkeypatch.delenv("MY_TEST_KEY", raising=False)
    monkeypatch.delenv("SEMICAP_KB__LLM__MODEL", raising=False)

    s = load_settings(tmp_path / "config.yaml")
    assert s.config_path == (tmp_path / "config.yaml").resolve()
    assert s.llm.model == "from-yaml"
    assert s.llm.api_key.get_secret_value() == "from-dotenv"

    monkeypatch.setenv("SEMICAP_KB__LLM__MODEL", "from-env")
    assert Settings().llm.model == "from-env"


def test_masking_never_leaks_secrets():
    s = Settings(
        llm={"api_key": "sk-test-1234567890"},
        database={"dsn": "postgresql://postgres:topsecret@127.0.0.1:5432/db"},
    )
    d = masked_dict(s)
    assert d["llm"]["api_key"].startswith("sk-") and d["llm"]["api_key"].endswith("90")
    assert "test-1234" not in d["llm"]["api_key"]
    assert d["database"]["dsn"] == "postgresql://postgres:***@127.0.0.1:5432/db"
    assert "topsecret" not in str(d)
    assert mask_secret("") == "(empty)"
    assert mask_secret("short") == "***"
    assert mask_dsn("postgresql://u@host/db") == "postgresql://u@host/db"


def test_validation_rejects_bad_values():
    with pytest.raises(ValidationError):
        EmbeddingCfg(dims=0)
    with pytest.raises(ValidationError):
        RerankCfg(threshold=1.5)
    with pytest.raises(ValidationError):
        Settings(rewrite={"mode": "nope"})


def test_missing_config_file_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_settings(tmp_path / "nope.yaml")
