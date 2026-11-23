"""Structured trace of one agent run. Shown in the demo, aggregated by the eval.

Usage inside a step:

    with tracer.step("filter", attempt=attempt) as ev:
        ev.input = {"constraints": hard.model_dump(), "n_movies": len(movies)}
        result = ...
        ev.output = {"n_passed": len(result)}

    with tracer.step("extract") as ev:
        resp = llm.complete_structured(...)
        ev.record_llm(resp)

The context manager fills timestamps/latency and stores exceptions in
`ev.error` before re-raising. Traces are written as one JSON object per line.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

StepName = Literal[
    "extract", "conflicts", "filter", "retrieve", "choose", "verify",
    "relax", "memory", "final",
]


class LLMUsage(BaseModel):
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    attempts: int = 1


class TraceEvent(BaseModel):
    step: StepName
    attempt: int = 0  # 0 = first pass, 1-2 = retries
    started_at: datetime
    latency_ms: float = 0.0
    input: dict[str, Any] = Field(default_factory=dict)
    output: dict[str, Any] = Field(default_factory=dict)
    llm: LLMUsage | None = None
    error: str | None = None

    def record_llm(self, response: Any) -> None:
        """Copy usage fields from an `LLMResponse` into `self.llm`.

        If the step makes several calls, usage is summed."""
        usage = LLMUsage(
            provider=response.provider,
            model=response.model,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            latency_ms=response.latency_ms,
            attempts=response.attempts,
        )
        if self.llm is None:
            self.llm = usage
        else:
            self.llm.input_tokens += usage.input_tokens
            self.llm.output_tokens += usage.output_tokens
            self.llm.latency_ms += usage.latency_ms
            self.llm.attempts += usage.attempts


class TraceTotals(BaseModel):
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    retries: int = 0
    relaxations: int = 0


class Trace(BaseModel):
    trace_id: str
    session_id: str | None = None
    request_id: str | None = Field(None, description="Test-set id when run by the eval.")
    system: Literal["agent", "agent_no_verifier", "baseline"] = "agent"
    user_prompt: str
    started_at: datetime
    events: list[TraceEvent] = Field(default_factory=list)
    totals: TraceTotals = Field(default_factory=TraceTotals)
    result: dict[str, Any] | None = Field(None, description="AgentResult.model_dump()")


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Tracer:
    def __init__(self, user_prompt: str, *, system: str = "agent",
                 session_id: str | None = None, request_id: str | None = None,
                 enabled: bool = True,
                 on_event: Callable[[str, TraceEvent], None] | None = None) -> None:
        self.enabled = enabled
        # Optional live hook (the demo's pipeline panel): called with ("start", ev)
        # when a step begins and ("end", ev) / ("error", ev) when it finishes.
        self.on_event = on_event
        self._t0 = time.perf_counter()
        self.trace = Trace(
            trace_id=uuid.uuid4().hex[:12],
            session_id=session_id,
            request_id=request_id,
            system=system,  # type: ignore[arg-type]
            user_prompt=user_prompt,
            started_at=_now(),
        )

    @classmethod
    def null(cls) -> "Tracer":
        """A tracer that records nothing (for calling steps outside the agent)."""
        return cls("", enabled=False)

    @property
    def events(self) -> list[TraceEvent]:
        return self.trace.events

    @contextmanager
    def step(self, name: StepName, attempt: int = 0) -> Iterator[TraceEvent]:
        """Time a step and append its event to the trace."""
        ev = TraceEvent(step=name, attempt=attempt, started_at=_now())
        t0 = time.perf_counter()
        self._notify("start", ev)
        try:
            yield ev
        except Exception as exc:
            ev.error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            ev.latency_ms = round((time.perf_counter() - t0) * 1000, 1)
            if self.enabled:
                self.trace.events.append(ev)
            self._notify("error" if ev.error else "end", ev)

    def _notify(self, phase: str, ev: TraceEvent) -> None:
        if self.on_event is None:
            return
        try:
            self.on_event(phase, ev)
        except Exception:  # noqa: BLE001 - a display problem must never break the agent
            pass

    def finish(self, result: BaseModel | None) -> Trace:
        """Compute totals, attach the final result, return the trace."""
        t = self.trace
        llm_events = [e for e in t.events if e.llm is not None]
        t.totals = TraceTotals(
            llm_calls=sum(e.llm.attempts for e in llm_events),
            input_tokens=sum(e.llm.input_tokens for e in llm_events),
            output_tokens=sum(e.llm.output_tokens for e in llm_events),
            latency_ms=round((time.perf_counter() - self._t0) * 1000, 1),
            retries=sum(1 for e in t.events
                        if e.step == "relax" and e.output.get("action") in ("relax", "rechoose")),
            relaxations=sum(1 for e in t.events if e.step == "relax" and e.output.get("action") == "relax"),
        )
        t.result = result.model_dump(mode="json") if result is not None else None
        return t

    @staticmethod
    def append_jsonl(trace: Trace, path: Path) -> None:
        """Append one trace as a JSON line (creates parent dirs)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(trace.model_dump_json() + "\n")
