"""Step 5 — pick 2-3 movies from the shortlist and explain them (LLM call 2)."""

from __future__ import annotations

from agent.llm import LLMClient, Message
from agent.memory import SessionMemory
from agent.prompts import load_prompt
from agent.schemas import Candidate, ChooseOutput, ExtractedRequest, PickCheck
from agent.trace import Tracer


def format_shortlist(candidates: list[Candidate]) -> str:
    """Render candidates for the prompt: id, title, year, genres, runtime,
    rating, overview and snippets labelled with their chunk_id."""
    blocks = []
    for c in candidates:
        lines = [
            f"### movie_id={c.movie_id} | {c.title} ({c.year}) | {', '.join(c.genres)} | "
            f"{c.runtime_min} min | {c.us_certification or 'unrated'}",
            f"Overview: {c.overview}",
        ]
        for s in c.snippets:
            lines.append(f'[{s.chunk_id}] review: "{s.text}"')
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _summary(request: ExtractedRequest) -> str:
    parts = []
    s = request.soft
    if s.description:
        parts.append(s.description)
    if s.mood:
        parts.append("mood: " + ", ".join(s.mood))
    if s.similar_to:
        parts.append("likes: " + ", ".join(s.similar_to))
    if request.audience.youngest_age is not None:
        parts.append(f"youngest viewer: {request.audience.youngest_age}")
    return "; ".join(parts) or "(no extra preferences)"


def format_feedback(feedback: list[PickCheck] | None) -> str:
    if not feedback:
        return ""
    lines = ["Your previous answer had problems. Fix them this time:"]
    for check in feedback:
        lines.append(f"- movie_id={check.pick.movie_id} ({check.pick.title}): " + "; ".join(check.details))
    return "\n".join(lines)


def choose(
    prompt: str,
    request: ExtractedRequest,
    candidates: list[Candidate],
    llm: LLMClient,
    tracer: Tracer,
    memory: SessionMemory | None = None,
    feedback: list[PickCheck] | None = None,
    attempt: int = 0,
) -> ChooseOutput:
    """Ask the LLM for 2-3 picks with a reason and a verbatim review quote.

    `feedback` = failed checks from the previous verifier pass. When given, the
    prompt lists what was wrong ("quote not found in chunk r_123_0") so the
    retry can fix it instead of repeating the mistake.
    """
    avoid = list(dict.fromkeys(list(request.soft.avoid) + (memory.disliked_traits if memory else [])))
    system, user = load_prompt(
        "choose",
        prompt=prompt,
        request_summary=_summary(request),
        shortlist=format_shortlist(candidates),
        avoid=", ".join(dict.fromkeys(avoid)) or "(none)",
        verifier_feedback=format_feedback(feedback),
    )
    with tracer.step("choose", attempt=attempt) as ev:
        ev.input = {"n_candidates": len(candidates), "with_feedback": bool(feedback)}
        resp = llm.complete_structured(system, [Message("user", user)], ChooseOutput, max_tokens=900)
        ev.record_llm(resp)
        out = resp.parsed
        ev.output = {"picks": [p.model_dump() for p in out.picks]}
    return out
