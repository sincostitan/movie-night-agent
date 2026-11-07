"""Step 3 — exact hard-constraint filtering on the movie table (no LLM, no RAG).

`violations()` is THE definition of "breaks a hard constraint". The filter,
the verifier and the eval metrics all call it, so they can never disagree.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from typing import Any

import pandas as pd

from agent.ratings import rating_allowed
from agent.schemas import HardConstraints
from agent.trace import Tracer


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _genres(movie: Mapping[str, Any]) -> list[str]:
    genres = movie.get("genres")
    if genres is None or isinstance(genres, float):
        return []
    return [str(g) for g in genres]


def violations(movie: Mapping[str, Any], hard: HardConstraints) -> list[str]:
    """Return human-readable violations for one movie row ([] = passes).

    `movie` needs keys: genres (list[str]), runtime_min, year, us_certification.
    Missing runtime/year fail a rule that needs them (conservative).
    Examples of returned strings: "genre Fantasy is excluded",
    "runtime 142 > 120", "rating R above PG-13", "unrated but limit is PG-13".
    """
    out: list[str] = []
    genres = _genres(movie)

    if hard.include_genres and not set(genres) & set(hard.include_genres):
        out.append(f"none of the genres {hard.include_genres}")
    for g in hard.exclude_genres:
        if g in genres:
            out.append(f"genre {g} is excluded")

    runtime = movie.get("runtime_min")
    if hard.max_runtime_min is not None:
        if _is_missing(runtime) or int(runtime) <= 0:
            out.append("runtime unknown")
        elif int(runtime) > hard.max_runtime_min:
            out.append(f"runtime {int(runtime)} > {hard.max_runtime_min}")

    year = movie.get("year")
    if hard.min_year is not None or hard.max_year is not None:
        if _is_missing(year):
            out.append("year unknown")
        else:
            year = int(year)
            if hard.min_year is not None and year < hard.min_year:
                out.append(f"year {year} < {hard.min_year}")
            if hard.max_year is not None and year > hard.max_year:
                out.append(f"year {year} > {hard.max_year}")

    if hard.max_age_rating is not None:
        rating = movie.get("us_certification")
        rating = None if _is_missing(rating) else str(rating)
        if not rating_allowed(rating, hard.max_age_rating):
            if rating:
                out.append(f"rating {rating} above {hard.max_age_rating}")
            else:
                out.append(f"unrated but limit is {hard.max_age_rating}")
    return out


def _rule_of(violation: str) -> str:
    if violation.startswith("none of the genres"):
        return "include_genres"
    if violation.startswith("genre "):
        return "exclude_genres"
    if violation.startswith("runtime"):
        return "runtime"
    if violation.startswith("year"):
        return "year"
    return "rating"


def hard_filter(
    movies: pd.DataFrame,
    hard: HardConstraints,
    exclude_ids: Iterable[int] = (),
    tracer: Tracer | None = None,
    attempt: int = 0,
) -> pd.DataFrame:
    """Rows of `movies` that pass every hard constraint and aren't excluded.

    `exclude_ids` = seen/rejected movies from memory + the `similar_to` movies
    themselves. Logs input size, output size and per-rule drop counts.
    """
    tracer = tracer or Tracer.null()
    with tracer.step("filter", attempt=attempt) as ev:
        exclude = {int(i) for i in exclude_ids}
        keep: list[bool] = []
        dropped: Counter[str] = Counter()
        for row in movies.to_dict("records"):
            if int(row["movie_id"]) in exclude:
                dropped["excluded_ids"] += 1
                keep.append(False)
                continue
            v = violations(row, hard)
            for rule in {_rule_of(x) for x in v}:
                dropped[rule] += 1
            keep.append(not v)
        result = movies[keep]
        ev.input = {
            "constraints": hard.model_dump(exclude_none=True),
            "n_movies": len(movies),
            "n_excluded_ids": len(exclude),
        }
        ev.output = {"n_passed": len(result), "dropped_by": dict(dropped)}
    return result
