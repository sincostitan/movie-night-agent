"""Baseline: the same LLM, asked directly. No movie table, no retrieval, no verifier.

It returns the same JSON shape as the agent (title, year, reason, quote) so
both go through identical metrics. The baseline has no reviews to quote, so
its quotes are checked against all reviews we hold for that movie; anything
not found counts as a hallucinated quote.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from agent.llm import LLMClient, Message, RateLimitError
from agent.trace import Trace, Tracer

BASELINE_SYSTEM = (
    "Recommend 2-3 movies that satisfy every requirement in the user's request. "
    "For each, give the exact title, release year, a short reason, and a short quote "
    "from a real review of the movie."
)


class BaselinePick(BaseModel):
    title: str
    year: int | None = None
    reason: str
    quote: str


class BaselineOutput(BaseModel):
    picks: list[BaselinePick] = Field(min_length=1, max_length=3)


def run_baseline(prompt: str, llm: LLMClient, request_id: str | None = None,
                 history: list[Message] | None = None) -> tuple[BaselineOutput | None, Trace]:
    """One structured LLM call; trace has a single 'choose' event with usage.

    `history` holds earlier turns for multi-turn test cases."""
    tracer = Tracer(prompt, system="baseline", request_id=request_id)
    out = None
    try:
        with tracer.step("choose") as ev:
            resp = llm.complete_structured(BASELINE_SYSTEM, (history or []) + [Message("user", prompt)],
                                           BaselineOutput, max_tokens=700)
            ev.record_llm(resp)
            out = resp.parsed
            ev.output = {"picks": [p.model_dump() for p in out.picks]}
    except RateLimitError:
        raise  # the eval stops and resumes later instead of scoring a failure
    except Exception:  # noqa: BLE001 - a failed baseline call is a result too
        pass
    return out, tracer.finish(out)
