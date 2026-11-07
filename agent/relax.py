"""Retry policy: decide how to recover when fewer than 2 picks pass the verifier.

Two different failure causes need two different fixes:

  * Too few candidates (fewer than MIN_CANDIDATES, so choose can't even run):
        the constraints are too tight -> relax ONE constraint, re-filter.
  * Enough candidates, but the LLM's picks failed checks (bad quote, id not
    in shortlist, ...):
        relaxing would not help -> re-run choose with the verifier feedback.

Relaxation ladder (weakest first). Never relaxed: max_age_rating and
exclude_genres — those protect the user and are explicit "no"s.
    1. max_runtime_min += 15
    2. max_runtime_min += 15 (again)
    3. min_year -= 5
    4. include_genres -> [] (drop)
"""

from __future__ import annotations

from typing import Literal

from agent.schemas import HardConstraints, Relaxation, VerificationReport

MIN_CANDIDATES = 2
MAX_RETRIES = 2

RetryAction = Literal["relax", "rechoose", "give_up"]


def next_action(
    n_candidates: int, report: VerificationReport | None, retries_used: int,
    max_retries: int = MAX_RETRIES,
) -> RetryAction:
    """Pick the recovery action. `report` is None when we never reached choose."""
    if retries_used >= max_retries:
        return "give_up"
    if report is None or n_candidates < MIN_CANDIDATES:
        return "relax"
    return "rechoose"


def relax_once(
    hard: HardConstraints, history: list[Relaxation]
) -> tuple[HardConstraints, Relaxation] | None:
    """Apply the next step of the ladder that changes something.

    Returns None when nothing relaxable is left (-> give up and tell the user).
    """
    runtime_steps = sum(1 for r in history if r.field == "max_runtime_min")
    year_steps = sum(1 for r in history if r.field == "min_year")
    new = hard.model_copy(deep=True)

    if hard.max_runtime_min is not None and runtime_steps < 2:
        new.max_runtime_min = hard.max_runtime_min + 15
        return new, Relaxation(
            field="max_runtime_min", before=hard.max_runtime_min, after=new.max_runtime_min,
            message=f"Few movies matched, so I allowed up to {new.max_runtime_min} minutes "
                    f"instead of {hard.max_runtime_min}.")
    if hard.min_year is not None and year_steps < 1:
        new.min_year = hard.min_year - 5
        return new, Relaxation(
            field="min_year", before=hard.min_year, after=new.min_year,
            message=f"Few movies matched, so I included movies from {new.min_year} onwards "
                    f"instead of {hard.min_year}.")
    if hard.include_genres:
        new.include_genres = []
        return new, Relaxation(
            field="include_genres", before=list(hard.include_genres), after=[],
            message=f"Few movies matched, so I no longer required {', '.join(hard.include_genres)}.")
    return None
