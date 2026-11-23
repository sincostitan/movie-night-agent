"""LLM_MODE=cloud/local, the page's model switch, and the judge that follows it (no network)."""

from __future__ import annotations

import pytest

from agent import llm as llm_mod
from agent.llm import LLMError, current_mode, get_client, mode_available, mode_settings


@pytest.fixture
def env(monkeypatch):
    for k in ("LLM_MODE", "LLM_PROVIDER", "LLM_MODEL", "CLOUD_MODEL", "LOCAL_MODEL", "LLM_API_KEY",
              "GEMINI_API_KEY", "JUDGE_PROVIDER", "JUDGE_MODEL", "JUDGE_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    return monkeypatch


def test_modes_pick_provider_and_model(env):
    assert mode_settings("cloud") == ("google", "gemini-3.5-flash-lite")
    assert mode_settings("Local") == ("ollama", "qwen3.5:9b")
    env.setenv("LOCAL_MODEL", "qwen3:4b-instruct")
    assert mode_settings("local") == ("ollama", "qwen3:4b-instruct")
    with pytest.raises(LLMError):
        mode_settings("gpu")


def test_get_client_follows_llm_mode(env):
    env.setenv("LLM_API_KEY", "test-key")
    env.setenv("LLM_MODE", "cloud")
    assert (get_client().provider, get_client().model) == ("google", "gemini-3.5-flash-lite")
    assert get_client(mode="local").provider == "ollama"            # the page's switch wins
    assert get_client("fake").provider == "fake"                     # explicit provider wins


def test_older_env_files_still_work(env):
    env.setenv("LLM_PROVIDER", "ollama")
    env.setenv("LLM_MODEL", "qwen3.5:9b")
    assert current_mode() == "local"
    assert (get_client().provider, get_client().model) == ("ollama", "qwen3.5:9b")


def test_cloud_needs_a_real_key(env):
    assert mode_available("cloud") == (False, "no Gemini key in .env")
    env.setenv("LLM_API_KEY", "your-gemini-key")
    assert mode_available("cloud")[0] is False
    env.setenv("LLM_API_KEY", "real-key")
    assert mode_available("cloud") == (True, "no Gemini key in .env")


class Tags:
    def __init__(self, names):
        self.names = names

    def json(self):
        return {"models": [{"name": n} for n in self.names]}


def test_local_needs_ollama_running_and_the_model(env):
    env.setattr(llm_mod.requests, "get", lambda *a, **k: Tags(["qwen3.5:9b", "qwen3:4b-instruct"]))
    assert mode_available("local")[0] is True
    env.setattr(llm_mod.requests, "get", lambda *a, **k: Tags(["llama3:latest"]))
    assert "not installed" in mode_available("local")[1]

    def down(*a, **k):
        raise llm_mod.requests.ConnectionError("refused")
    env.setattr(llm_mod.requests, "get", down)
    assert mode_available("local") == (False, "Ollama is not running")


def test_judge_uses_the_partner_model_of_the_mode(env):
    from eval.judge import judge_client
    env.setenv("LLM_API_KEY", "test-key")
    env.setenv("LLM_MODE", "cloud")
    assert judge_client().model == "gemini-2.5-flash-lite"
    env.setenv("LLM_MODE", "local")
    assert (judge_client().provider, judge_client().model) == ("ollama", "qwen3:4b-instruct")
    env.setenv("JUDGE_PROVIDER", "google")
    env.setenv("JUDGE_MODEL", "gemini-3.5-flash-lite")
    assert judge_client().model == "gemini-3.5-flash-lite"
