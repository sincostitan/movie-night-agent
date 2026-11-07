"""Provider-agnostic LLM client.

All LLM calls in the project (agent, baseline, judge) go through `get_client()`.
Provider and model come from `.env`:

    LLM_PROVIDER=ollama | google | fake      (free options; ollama is the default)
    LLM_MODEL=<model id for that provider>

Adding a provider = one class implementing `LLMClient` + one line in
`_PROVIDERS`. No other module may import a provider SDK directly.

Structured output strategy:
  1. Send the pydantic JSON schema to the provider's JSON mode
     (Ollama `format=<schema>`, Gemini `responseMimeType=application/json`).
  2. Validate with pydantic. On a validation error send ONE repair request
     containing the error. Each attempt counts as an LLM call in the trace.
"""

from __future__ import annotations

import copy
import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Generic, Literal, Protocol, TypeVar

import requests
from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError

load_dotenv()

T = TypeVar("T", bound=BaseModel)


@dataclass
class Message:
    role: Literal["user", "assistant"]
    content: str


@dataclass
class LLMResponse(Generic[T]):
    """What every call returns. Usage fields feed the trace and the eval."""

    text: str
    parsed: T | None
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    attempts: int = 1  # >1 if a JSON repair round-trip was needed


class LLMError(RuntimeError):
    """Raised when the provider fails or output can't be parsed after repair."""


class LLMClient(Protocol):
    provider: str
    model: str

    def complete(
        self,
        system: str,
        messages: list[Message],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResponse[BaseModel]:
        """Free-text completion. `parsed` is None."""
        ...

    def complete_structured(
        self,
        system: str,
        messages: list[Message],
        schema: type[T],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResponse[T]:
        """Completion that must validate against `schema`. Raises LLMError otherwise."""
        ...


# --------------------------------------------------------------------------- #
# Helpers shared by providers
# --------------------------------------------------------------------------- #

def inline_schema(schema: type[BaseModel]) -> dict[str, Any]:
    """Pydantic JSON schema with all $ref/$defs inlined (some backends can't follow refs)."""
    raw = schema.model_json_schema()
    defs = raw.pop("$defs", {})

    def resolve(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                name = node["$ref"].split("/")[-1]
                return resolve(copy.deepcopy(defs[name]))
            return {k: resolve(v) for k, v in node.items()
                    if not (k == "title" and isinstance(v, str))}  # drop schema titles, keep fields
        if isinstance(node, list):
            return [resolve(x) for x in node]
        return node

    return resolve(raw)


_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def extract_json(text: str) -> str:
    """Strip thinking tags / code fences and return the outermost JSON object."""
    text = _FENCE.sub("", _THINK.sub("", text)).strip()
    start, end = text.find("{"), text.rfind("}")
    return text[start : end + 1] if start != -1 and end > start else text


class _StructuredMixin:
    """`complete_structured` on top of a provider's `_chat(system, messages, schema_dict)`."""

    provider: str
    model: str

    def _chat(self, system: str, messages: list[Message], json_schema: dict | None,
              temperature: float, max_tokens: int) -> tuple[str, int, int]:
        raise NotImplementedError

    def complete(self, system, messages, *, temperature=0.0, max_tokens=1024):
        t0 = time.perf_counter()
        text, n_in, n_out = self._chat(system, messages, None, temperature, max_tokens)
        return LLMResponse(text=_THINK.sub("", text).strip(), parsed=None, provider=self.provider,
                           model=self.model, input_tokens=n_in, output_tokens=n_out,
                           latency_ms=round((time.perf_counter() - t0) * 1000, 1))

    def complete_structured(self, system, messages, schema, *, temperature=0.0, max_tokens=1024):
        json_schema = inline_schema(schema)
        system = (
            f"{system}\n\nReply with ONE JSON object matching this JSON schema, nothing else:\n"
            f"{json.dumps(json_schema)}"
        )
        t0 = time.perf_counter()
        msgs = list(messages)
        n_in = n_out = 0
        last_error = ""
        for attempt in (1, 2):
            text, i, o = self._chat(system, msgs, json_schema, temperature, max_tokens)
            n_in, n_out = n_in + i, n_out + o
            try:
                parsed = schema.model_validate_json(extract_json(text))
                return LLMResponse(text=text, parsed=parsed, provider=self.provider,
                                   model=self.model, input_tokens=n_in, output_tokens=n_out,
                                   latency_ms=round((time.perf_counter() - t0) * 1000, 1),
                                   attempts=attempt)
            except ValidationError as exc:
                last_error = str(exc)[:1500]
                msgs = msgs + [
                    Message("assistant", text),
                    Message("user", f"That JSON is invalid:\n{last_error}\nReturn the corrected JSON only."),
                ]
        raise LLMError(f"{self.provider}/{self.model}: invalid JSON after repair: {last_error}")


# --------------------------------------------------------------------------- #
# Providers
# --------------------------------------------------------------------------- #

class OllamaClient(_StructuredMixin):
    """Local models through the Ollama REST API. Free, no key."""

    provider = "ollama"

    def __init__(self, model: str, host: str | None = None, num_ctx: int = 12288,
                 timeout_s: int = 600) -> None:
        self.model = model or "qwen3.5:9b"
        self.host = (host or os.getenv("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")
        self.num_ctx = num_ctx
        self.timeout_s = timeout_s

    def _chat(self, system, messages, json_schema, temperature, max_tokens):
        body: dict[str, Any] = {
            "model": self.model,
            "stream": False,
            "think": False,  # qwen3 thinking mode is slow and not needed here
            "messages": [{"role": "system", "content": system}]
            + [{"role": m.role, "content": m.content} for m in messages],
            "options": {"temperature": temperature, "num_predict": max_tokens,
                        "num_ctx": self.num_ctx, "seed": 42},
        }
        if json_schema is not None:
            body["format"] = json_schema
        try:
            r = requests.post(f"{self.host}/api/chat", json=body, timeout=self.timeout_s)
            if r.status_code == 400 and "think" in r.text:  # model without thinking support
                body.pop("think")
                r = requests.post(f"{self.host}/api/chat", json=body, timeout=self.timeout_s)
            r.raise_for_status()
        except requests.RequestException as exc:
            raise LLMError(f"Ollama request failed ({self.host}): {exc}. Is `ollama serve` running?") from exc
        data = r.json()
        return data["message"]["content"], data.get("prompt_eval_count", 0), data.get("eval_count", 0)


class GeminiClient(_StructuredMixin):
    """Google Gemini REST API (free tier key from Google AI Studio). Optional fallback."""

    provider = "google"
    URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    def __init__(self, model: str, api_key: str | None = None, timeout_s: int = 120) -> None:
        self.model = model or "gemini-2.5-flash"
        self.api_key = api_key or os.getenv("LLM_API_KEY", "")
        if not self.api_key:
            raise LLMError("GeminiClient needs an API key (LLM_API_KEY / JUDGE_API_KEY in .env)")
        self.timeout_s = timeout_s

    def _chat(self, system, messages, json_schema, temperature, max_tokens):
        config: dict[str, Any] = {"temperature": temperature, "maxOutputTokens": max_tokens}
        if json_schema is not None:
            config["responseMimeType"] = "application/json"
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "model" if m.role == "assistant" else "user",
                          "parts": [{"text": m.content}]} for m in messages],
            "generationConfig": config,
        }
        try:
            r = requests.post(self.URL.format(model=self.model), json=body, timeout=self.timeout_s,
                              headers={"x-goog-api-key": self.api_key})
            r.raise_for_status()
        except requests.RequestException as exc:
            raise LLMError(f"Gemini request failed: {exc}") from exc
        data = r.json()
        text = "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])
        usage = data.get("usageMetadata", {})
        return text, usage.get("promptTokenCount", 0), usage.get("candidatesTokenCount", 0)


@dataclass
class FakeLLM(_StructuredMixin):
    """Deterministic client for unit tests and offline development.

    Returns queued responses in order. Usage:
        fake = FakeLLM(responses=['{"hard": {...}, ...}', '{"picks": [...]}'])
    """

    responses: list[str] = field(default_factory=list)
    provider: str = "fake"
    model: str = "fake"
    calls: list[tuple[str, list[Message]]] = field(default_factory=list)

    def _chat(self, system, messages, json_schema, temperature, max_tokens):
        self.calls.append((system, list(messages)))
        if not self.responses:
            raise LLMError("FakeLLM: no responses left")
        text = self.responses.pop(0)
        return text, len(system.split()) + sum(len(m.content.split()) for m in messages), len(text.split())


_PROVIDERS: dict[str, type] = {
    "fake": FakeLLM,
    "ollama": OllamaClient,
    "google": GeminiClient,
}


def get_client(provider: str | None = None, model: str | None = None,
               api_key: str | None = None) -> LLMClient:
    """Build the client named in `.env` (or the explicit arguments).

    The judge in eval/ calls this with JUDGE_PROVIDER / JUDGE_MODEL so it can
    use a different model from the agent.
    """
    provider = (provider or os.getenv("LLM_PROVIDER") or "ollama").strip()
    model = (model or os.getenv("LLM_MODEL") or "").strip()
    if provider == "fake":
        return FakeLLM()
    if provider == "ollama":
        return OllamaClient(model)
    if provider == "google":
        return GeminiClient(model, api_key=api_key)
    raise LLMError(f"Unknown LLM_PROVIDER {provider!r}; choose one of {sorted(_PROVIDERS)}")
