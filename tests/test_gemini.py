"""Gemini client and rate-limit handling, with the HTTP layer faked (no network)."""

from __future__ import annotations

import json

import numpy as np
import pytest
from pydantic import BaseModel

from agent.llm import GeminiClient, LLMError, Message, RateLimitError, parse_duration
from agent.orchestrator import AgentConfig, MovieAgent, new_memory
from agent.retrieve import ChunkIndex


class Answer(BaseModel):
    title: str
    year: int


class FakeResponse:
    def __init__(self, status: int, body: dict, headers: dict | None = None) -> None:
        self.status_code = status
        self._body = body
        self.headers = {"content-type": "application/json", **(headers or {})}
        self.text = json.dumps(body)

    def json(self) -> dict:
        return self._body


def ok(text: str, tokens=(100, 20, 5)) -> FakeResponse:
    return FakeResponse(200, {
        "candidates": [{"content": {"parts": [{"text": "hmm", "thought": True}, {"text": text}]}}],
        "usageMetadata": {"promptTokenCount": tokens[0], "candidatesTokenCount": tokens[1],
                          "thoughtsTokenCount": tokens[2]}})


def limited(delay: str, quota_id: str) -> FakeResponse:
    return FakeResponse(429, {"error": {
        "code": 429, "status": "RESOURCE_EXHAUSTED",
        "message": f"You exceeded your current quota. Please retry in {delay}.",
        "details": [
            {"@type": "type.googleapis.com/google.rpc.QuotaFailure",
             "violations": [{"quotaMetric": "generativelanguage.googleapis.com/generate_content_free_tier_requests",
                             "quotaId": quota_id}]},
            {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": delay},
        ]}})


def client(model="gemini-3.5-flash-lite", **kw) -> GeminiClient:
    return GeminiClient(model, api_key="test-key", **kw)


def test_structured_call_uses_json_mode_minimal_thinking_and_counts_tokens(fake_http):
    fake_http["queue"] = [ok('{"title": "Heat", "year": 1995}')]
    resp = client().complete_structured("Answer in JSON.", [Message("user", "a heist movie")], Answer)
    assert resp.parsed == Answer(title="Heat", year=1995)          # thought part dropped
    assert (resp.provider, resp.input_tokens, resp.output_tokens) == ("google", 100, 25)
    config = fake_http["bodies"][0]["generationConfig"]
    assert config["responseMimeType"] == "application/json"
    assert config["thinkingConfig"] == {"thinkingLevel": "minimal"}
    assert config["seed"] == 42


def test_gemini_25_sends_no_thinking_level(fake_http):
    fake_http["queue"] = [ok("hi")]
    client("gemini-2.5-flash-lite").complete("sys", [Message("user", "hi")])
    assert "thinkingConfig" not in fake_http["bodies"][0]["generationConfig"]


def test_unsupported_thinking_level_falls_back(fake_http):
    fake_http["queue"] = [FakeResponse(400, {"error": {"message": "thinking_level minimal is not supported"}}),
                          ok("hi")]
    resp = client("gemini-4-neon").complete("sys", [Message("user", "hi")])
    assert resp.text == "hi"
    assert fake_http["bodies"][1]["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "low"}


def test_per_minute_limit_is_waited_out(fake_http):
    fake_http["queue"] = [limited("12.5s", "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"), ok("hi")]
    assert client().complete("sys", [Message("user", "hi")]).text == "hi"
    assert fake_http["sleeps"] == [13.0]


def test_daily_limit_raises_even_with_short_delay(fake_http):
    fake_http["queue"] = [limited("20s", "GenerateRequestsPerDayPerProjectPerModel-FreeTier")]
    with pytest.raises(RateLimitError) as info:
        client().complete("sys", [Message("user", "hi")])
    assert info.value.daily is True
    assert fake_http["sleeps"] == []


def test_overloaded_model_is_retried(fake_http):
    fake_http["queue"] = [FakeResponse(503, {"error": {"message": "The model is overloaded."}}), ok("hi")]
    assert client().complete("sys", [Message("user", "hi")]).text == "hi"


def test_bad_key_and_missing_key_are_clear_errors(fake_http, monkeypatch):
    fake_http["queue"] = [FakeResponse(400, {"error": {"message": "API key not valid. Please pass a valid API key."}})]
    with pytest.raises(LLMError, match="rejected the API key"):
        client().complete("sys", [Message("user", "hi")])
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(LLMError, match="aistudio.google.com"):
        GeminiClient("gemini-3.5-flash-lite")


def test_parse_duration():
    assert parse_duration("2m59.5s") == pytest.approx(179.5)
    assert parse_duration("7.66s") == pytest.approx(7.66)
    assert parse_duration("1h2m") == 3720
    assert parse_duration("120ms") == pytest.approx(0.12)
    assert parse_duration("30") == 30
    assert parse_duration("soon") is None


def test_long_wait_raises_with_retry_time(fake_http):
    fake_http["queue"] = [limited("7m12.5s", "GenerateRequestsPerMinutePerProjectPerModel-FreeTier")]
    with pytest.raises(RateLimitError) as info:
        client(max_wait_s=60).complete("sys", [Message("user", "hi")])
    assert info.value.retry_after_s == pytest.approx(432.5)
    assert info.value.daily is False


def test_invalid_json_goes_to_repair_round(fake_http):
    fake_http["queue"] = [ok('{"title": "Heat", "year": "nineteen"}'), ok('{"title": "Heat", "year": 1995}')]
    resp = client().complete_structured("Answer in JSON.", [Message("user", "q")], Answer)
    assert resp.parsed.year == 1995 and resp.attempts == 2
    assert "invalid" in fake_http["bodies"][1]["contents"][-1]["parts"][0]["text"]


class LimitedLLM:
    provider, model = "google", "test-model"

    def complete_structured(self, *a, **kw):
        raise RateLimitError("limit", retry_after_s=420, daily=True)

    complete = complete_structured


def test_agent_explains_rate_limit_to_user(movies, chunks):
    index = ChunkIndex(chunks, np.zeros((len(chunks), 4), dtype=np.float32))
    agent = MovieAgent(movies, index, None, LimitedLLM(), AgentConfig(trace_dir=None))
    result, _ = agent.recommend("a heist movie", new_memory())
    assert result.status == "error"
    assert "usage limit" in result.message and "7 minutes" in result.message

    agent.config.raise_rate_limits = True  # what the eval uses
    with pytest.raises(RateLimitError):
        agent.recommend("a heist movie", new_memory())
