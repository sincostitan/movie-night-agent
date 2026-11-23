"""Provider-agnostic LLM client.

All LLM calls in the project (agent, baseline, judge) go through `get_client()`.
Provider and model come from `.env`:

    LLM_PROVIDER=google | ollama | fake   (free options)
    LLM_MODEL=<model id for that provider>
    LLM_API_KEY=<key, hosted providers only>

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


class RateLimitError(LLMError):
    """The provider's free-tier limit is reached and the wait is too long to sit out.

    `retry_after_s` is the provider's own estimate (None if unknown). `daily` is
    True when a per-day quota (not a per-minute one) ran out."""

    def __init__(self, message: str, retry_after_s: float | None = None, daily: bool = False) -> None:
        super().__init__(message)
        self.retry_after_s = retry_after_s
        self.daily = daily


_DURATION = re.compile(r"(?:(\d+(?:\.\d+)?)h)?(?:(\d+(?:\.\d+)?)m(?!s))?(?:(\d+(?:\.\d+)?)s)?(?:(\d+(?:\.\d+)?)ms)?$")


def parse_duration(text: str | None) -> float | None:
    """'2m59.5s' / '7.66s' / '1h2m' / '120ms' / '30' -> seconds. None if unreadable."""
    if not text:
        return None
    text = text.strip()
    try:
        return float(text)
    except ValueError:
        pass
    m = _DURATION.match(text)
    if not m or not any(m.groups()):
        return None
    h, mins, sec, ms = (float(g) if g else 0.0 for g in m.groups())
    return h * 3600 + mins * 60 + sec + ms / 1000


def human_wait(seconds: float | None) -> str:
    """Seconds -> 'about 40 seconds' / 'about 7 minutes' / 'about 2 hours'."""
    if seconds is None:
        return "a little while"
    if seconds < 90:
        return f"about {max(1, round(seconds))} seconds"
    if seconds < 5400:
        return f"about {round(seconds / 60)} minutes"
    return f"about {round(seconds / 3600)} hours"


def _max_wait(explicit: float | None) -> float:
    """Longest rate-limit pause to sit out (LLM_MAX_WAIT_S in .env, default 60 s)."""
    if explicit is not None:
        return float(explicit)
    return float(os.getenv("LLM_MAX_WAIT_S") or 60)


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
    """Google Gemini API (free key from https://aistudio.google.com/apikey).

    Free-tier rate limits: on HTTP 429 the client waits
    when Google's suggested delay is at most `max_wait_s` (LLM_MAX_WAIT_S,
    default 60 s), otherwise it raises `RateLimitError` (daily quota or long
    pause). Thinking is kept to the minimum: this project wants a small, fast
    model and does its own checking in code.
    """

    provider = "google"
    URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    DEFAULT_MODEL = "gemini-3.5-flash-lite"

    def __init__(self, model: str, api_key: str | None = None, timeout_s: int = 120,
                 max_wait_s: float | None = None) -> None:
        self.model = model or self.DEFAULT_MODEL
        self.api_key = (api_key or os.getenv("LLM_API_KEY") or os.getenv("GEMINI_API_KEY") or "").strip()
        if not self.api_key:
            raise LLMError("Gemini needs an API key: set LLM_API_KEY in .env "
                           "(free key at https://aistudio.google.com/apikey)")
        self.timeout_s = timeout_s
        self.max_wait_s = _max_wait(max_wait_s)
        # Gemini 2.5 Flash-Lite thinks only when asked; newer models take a level.
        self.thinking: str | None = None if "2.5" in self.model else "minimal"

    @staticmethod
    def _wait_for(r: requests.Response) -> tuple[float | None, bool]:
        """Google's suggested wait after a 429, and whether a per-day quota ran out."""
        try:
            err = r.json().get("error", {})
        except ValueError:
            return parse_duration(r.headers.get("retry-after")), False
        wait, daily = None, False
        for d in err.get("details", []):
            if "RetryInfo" in d.get("@type", ""):
                wait = parse_duration(d.get("retryDelay"))
            for v in d.get("violations", []):
                daily |= "perday" in (v.get("quotaId", "") + v.get("quotaMetric", "")).lower()
        if wait is None:
            m = re.search(r"retry in ([0-9hms.]+)", err.get("message", ""))
            wait = parse_duration(m.group(1).rstrip(".")) if m else None
        return wait, daily

    def _body(self, system, messages, json_schema, temperature, max_tokens) -> dict[str, Any]:
        config: dict[str, Any] = {"temperature": temperature, "maxOutputTokens": max_tokens, "seed": 42}
        if json_schema is not None:
            config["responseMimeType"] = "application/json"
        if self.thinking:
            config["thinkingConfig"] = {"thinkingLevel": self.thinking}
        return {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "model" if m.role == "assistant" else "user",
                          "parts": [{"text": m.content}]} for m in messages],
            "generationConfig": config,
        }

    def _chat(self, system, messages, json_schema, temperature, max_tokens):
        headers = {"x-goog-api-key": self.api_key}
        url = self.URL.format(model=self.model)
        waited = 0.0
        for attempt in range(8):
            body = self._body(system, messages, json_schema, temperature, max_tokens)
            try:
                r = requests.post(url, json=body, headers=headers, timeout=self.timeout_s)
            except requests.RequestException as exc:
                if attempt < 2:
                    time.sleep(2 * (attempt + 1))
                    continue
                raise LLMError(f"Gemini request failed: {exc}") from exc
            if r.status_code == 429:
                wait, daily = self._wait_for(r)
                if wait is not None and not daily and waited + wait <= self.max_wait_s:
                    time.sleep(wait + 0.5)
                    waited += wait + 0.5
                    continue
                kind = "daily" if daily else "per-minute"
                raise RateLimitError(
                    f"Gemini free {kind} limit reached for {self.model}; try again in {human_wait(wait)}.",
                    retry_after_s=wait, daily=daily)
            if r.status_code == 400 and self.thinking and "think" in r.text.lower():
                # this model doesn't take that thinking level: try "low", then the default
                self.thinking = "low" if self.thinking == "minimal" else None
                continue
            if r.status_code in (500, 502, 503, 504) and attempt < 3:  # 503 = model overloaded
                time.sleep(3 * (attempt + 1))
                continue
            if r.status_code in (401, 403) or (r.status_code == 400 and "API key" in r.text):
                raise LLMError("Gemini rejected the API key (check LLM_API_KEY in .env)")
            if r.status_code == 404:
                raise LLMError(f"Gemini has no model {self.model!r} (check LLM_MODEL in .env)")
            if r.status_code >= 400:
                raise LLMError(f"Gemini error {r.status_code}: {r.text[:300]}")
            data = r.json()
            usage = data.get("usageMetadata", {})
            n_in = usage.get("promptTokenCount", 0)
            n_out = usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0)
            candidates = data.get("candidates") or []
            parts = (candidates[0].get("content") or {}).get("parts", []) if candidates else []
            # thought summaries are flagged `thought: true`; keep only the answer
            text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
            return text, n_in, n_out  # empty text (e.g. blocked) -> repair round / clear error
        raise LLMError("Gemini: too many retries")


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


# The two ready-made setups. `LLM_MODE=cloud|local` in .env picks one, and the
# demo page can switch between them live when both are available.
MODES: dict[str, dict[str, str]] = {
    "cloud": {"provider": "google", "model": "gemini-3.5-flash-lite",
              "judge_model": "gemini-2.5-flash-lite", "label": "Cloud · Gemini", "model_env": "CLOUD_MODEL"},
    "local": {"provider": "ollama", "model": "qwen3.5:9b",
              "judge_model": "qwen3:4b-instruct", "label": "Local · qwen", "model_env": "LOCAL_MODEL"},
}
_PLACEHOLDER_KEYS = {"", "your-gemini-key", "your-groq-key"}


def mode_settings(mode: str) -> tuple[str, str]:
    """(provider, model) for "cloud" or "local"; CLOUD_MODEL / LOCAL_MODEL override the model."""
    m = MODES.get(mode.strip().lower())
    if m is None:
        raise LLMError(f"Unknown LLM_MODE {mode!r}; use 'cloud' or 'local'")
    return m["provider"], (os.getenv(m["model_env"]) or m["model"]).strip()


def current_mode() -> str | None:
    """The mode .env asks for: LLM_MODE, or guessed from LLM_PROVIDER (older .env files)."""
    mode = (os.getenv("LLM_MODE") or "").strip().lower()
    if mode:
        return mode
    return {"google": "cloud", "ollama": "local"}.get((os.getenv("LLM_PROVIDER") or "ollama").strip())


def mode_available(mode: str) -> tuple[bool, str]:
    """Can this computer use the mode right now? (ok, reason if not). Used by the page toggle."""
    provider, model = mode_settings(mode)
    if provider == "google":
        key = (os.getenv("LLM_API_KEY") or os.getenv("GEMINI_API_KEY") or "").strip()
        return (key not in _PLACEHOLDER_KEYS), "no Gemini key in .env"
    host = (os.getenv("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")
    try:
        names = {m["name"] for m in requests.get(f"{host}/api/tags", timeout=1.5).json().get("models", [])}
    except (requests.RequestException, ValueError):
        return False, "Ollama is not running"
    if model in names or f"{model}:latest" in names:
        return True, ""
    return False, f"model {model} is not installed (ollama pull {model})"


def get_client(provider: str | None = None, model: str | None = None,
               api_key: str | None = None, mode: str | None = None) -> LLMClient:
    """Build the client named in `.env` (or the explicit arguments).

    Order: explicit `mode`, explicit `provider`, LLM_MODE, then LLM_PROVIDER /
    LLM_MODEL (older .env files and the hosted app's secrets). The judge in
    eval/ passes JUDGE_PROVIDER / JUDGE_MODEL so it can use a different model.
    """
    mode = mode or (None if provider else (os.getenv("LLM_MODE") or "").strip() or None)
    if mode:
        provider, mode_model = mode_settings(mode)
        model = model or mode_model
    provider = (provider or os.getenv("LLM_PROVIDER") or "ollama").strip()
    model = (model or os.getenv("LLM_MODEL") or "").strip()
    if provider == "fake":
        return FakeLLM()
    if provider == "ollama":
        return OllamaClient(model)
    if provider == "google":
        return GeminiClient(model, api_key=api_key)
    raise LLMError(f"Unknown LLM_PROVIDER {provider!r}; choose one of {sorted(_PROVIDERS)}")
