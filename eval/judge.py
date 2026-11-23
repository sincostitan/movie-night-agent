"""LLM-as-judge relevance score (1-5) for one pick.

The judge sees the user's request and the movie's facts (title, year, genres,
runtime, rating, overview) — NOT the system's reason, so a persuasive
explanation can't inflate the score. Use a different model from the agent if
possible (JUDGE_PROVIDER / JUDGE_MODEL in .env) to limit self-preference.
We hand-label ~20 picks to report judge-human agreement.

Rubric:
  5 = clearly what the user asked for (mood, style and audience all fit)
  4 = good fit with one minor mismatch
  3 = acceptable but generic
  2 = weak fit (wrong mood or style)
  1 = unsuitable
"""

from __future__ import annotations

import os

from pydantic import BaseModel, Field

from agent.llm import MODES, LLMClient, Message, get_client

JUDGE_SYSTEM = (
    "You rate how well a movie fits a viewer's request, from 1 to 5.\n" + __doc__.split("Rubric:")[1]
    + "\nIgnore hard rules like runtime or rating (they are checked elsewhere); judge mood, "
    "style, story and audience fit. Give a one-sentence rationale."
)


class JudgeScore(BaseModel):
    rationale: str
    score: int = Field(ge=1, le=5)


def judge_client() -> LLMClient:
    """The judge model: JUDGE_PROVIDER / JUDGE_MODEL if set, otherwise the partner model
    of LLM_MODE (cloud: gemini-2.5-flash-lite, local: qwen3:4b-instruct)."""
    mode = (os.getenv("LLM_MODE") or "").strip().lower()
    if not os.getenv("JUDGE_PROVIDER") and mode in MODES:
        return get_client(MODES[mode]["provider"], os.getenv("JUDGE_MODEL") or MODES[mode]["judge_model"],
                          api_key=os.getenv("JUDGE_API_KEY") or None)
    provider = os.getenv("JUDGE_PROVIDER") or os.getenv("LLM_PROVIDER")
    model = os.getenv("JUDGE_MODEL") or (os.getenv("LLM_MODEL") if provider == os.getenv("LLM_PROVIDER") else "")
    return get_client(provider, model, api_key=os.getenv("JUDGE_API_KEY") or None)


def judge_pick(prompt: str, movie: dict, llm: LLMClient) -> JudgeScore:
    facts = (
        f"Title: {movie.get('title')} ({movie.get('year')})\n"
        f"Genres: {', '.join(movie.get('genres') or [])}\n"
        f"Runtime: {movie.get('runtime_min')} min, rating: {movie.get('us_certification') or 'unrated'}\n"
        f"Overview: {movie.get('overview')}"
    )
    msg = f"Viewer's request:\n{prompt}\n\nMovie:\n{facts}"
    return llm.complete_structured(JUDGE_SYSTEM, [Message("user", msg)], JudgeScore,
                                   max_tokens=200).parsed
