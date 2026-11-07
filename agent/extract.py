"""Step 1 — turn the user's prompt into an `ExtractedRequest` (LLM call 1)."""

from __future__ import annotations

from datetime import date

from agent.llm import LLMClient, Message
from agent.memory import SessionMemory
from agent.prompts import load_prompt
from agent.schemas import ExtractedRequest
from agent.trace import Tracer


def build_extract_messages(prompt: str, memory: SessionMemory | None) -> tuple[str, str]:
    """Return (system, user) text for the extraction call.

    When `memory` has a previous request or feedback, include them so the LLM
    *updates* the constraints instead of starting over (e.g. "too violent"
    -> add "violence" to soft.avoid).
    """
    context = memory.as_prompt_context() if memory else ""
    return load_prompt(
        "extract",
        prompt=prompt,
        memory_context=context,
        current_year=str(date.today().year),
    )


def extract(
    prompt: str,
    llm: LLMClient,
    tracer: Tracer,
    memory: SessionMemory | None = None,
) -> ExtractedRequest:
    """Call the LLM with structured output and return the validated request.

    Raises LLMError if the output can't be validated after one repair attempt.
    Records one trace event (step="extract") with token usage and latency.
    """
    system, user = build_extract_messages(prompt, memory)
    with tracer.step("extract") as ev:
        ev.input = {"prompt": prompt, "has_memory": bool(memory and memory.as_prompt_context())}
        resp = llm.complete_structured(system, [Message("user", user)], ExtractedRequest,
                                       max_tokens=800)
        ev.record_llm(resp)
        request = resp.parsed
        ev.output = {"request": request.model_dump(mode="json", exclude_defaults=True)}
    return request
