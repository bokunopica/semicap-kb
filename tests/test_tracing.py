"""Tracing config -> LangSmith env vars."""

import os

from semicap_kb.config import Settings
from semicap_kb.tracing import configure_tracing, tracing_active

TRACE_KEYS = (
    "LANGSMITH_TRACING",
    "LANGCHAIN_TRACING_V2",
    "LANGSMITH_PROJECT",
    "LANGCHAIN_PROJECT",
    "LANGSMITH_API_KEY",
    "LANGCHAIN_API_KEY",
    "LANGSMITH_ENDPOINT",
    "LANGCHAIN_ENDPOINT",
)


def _clear(monkeypatch):
    for k in TRACE_KEYS:
        monkeypatch.delenv(k, raising=False)


def test_off_by_default_sets_nothing(monkeypatch):
    _clear(monkeypatch)
    s = Settings()
    assert s.tracing.langsmith is False
    assert configure_tracing(s) == {}
    assert not any(k in os.environ for k in TRACE_KEYS)
    assert tracing_active() is False


def test_enabled_maps_to_env(monkeypatch):
    _clear(monkeypatch)
    s = Settings(
        tracing={
            "langsmith": True,
            "project": "my-proj",
            "api_key": "ls-test-key",
            "endpoint": "http://127.0.0.1:1985",
        }
    )
    out = configure_tracing(s)
    try:
        assert os.environ["LANGSMITH_TRACING"] == "true"
        assert os.environ["LANGCHAIN_TRACING_V2"] == "true"
        assert os.environ["LANGSMITH_PROJECT"] == "my-proj"
        assert os.environ["LANGCHAIN_PROJECT"] == "my-proj"
        assert os.environ["LANGSMITH_API_KEY"] == "ls-test-key"
        assert os.environ["LANGSMITH_ENDPOINT"] == "http://127.0.0.1:1985"
        assert out["LANGSMITH_PROJECT"] == "my-proj"
        assert tracing_active() is True
    finally:
        for k in TRACE_KEYS:
            os.environ.pop(k, None)


def test_existing_env_wins(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    s = Settings(tracing={"langsmith": True, "project": "x"})
    assert configure_tracing(s) == {}
    assert os.environ["LANGSMITH_TRACING"] == "false"
    assert "LANGSMITH_PROJECT" not in os.environ
    assert tracing_active() is False
