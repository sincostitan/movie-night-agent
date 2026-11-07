"""Step 2 — detect and resolve conflicts between constraints.

The LLM reports conflicts it notices, but we also check in code because the
LLM can miss them (or invent them). Code checks use the movie table (e.g. the
real rating of a `similar_to` title), so they are deterministic.

Resolution policy (applies in this order):
  1. The audience age limit always wins (safety). A `similar_to` movie that
     is too mature stays only as a style signal for retrieval.
  2. Explicit exclusions beat references ("not fantasy" beats "like Harry Potter").
  3. A reversed year range (min_year > max_year) is swapped and the user is told.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd
from rapidfuzz import fuzz, process

from agent.ratings import max_rating_for_age, rating_allowed, stricter
from agent.schemas import Conflict, ExtractedRequest, HardConstraints
from agent.trace import Tracer

# Conflict kinds that code can check itself when the reference titles are found.
CODE_CHECKED = {"rating_vs_audience", "genre_vs_reference", "genre_include_exclude", "year_range"}
MATCH_CUTOFF = 86


def _norm_title(t: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", t.lower()).strip()


@dataclass
class Resolution:
    applied: HardConstraints
    conflicts: list[Conflict]
    reference_ids: list[int] = field(default_factory=list)  # matched similar_to movies
    unmatched_titles: list[str] = field(default_factory=list)


def lookup_titles(titles: list[str], movies: pd.DataFrame, per_title: int = 3) -> pd.DataFrame:
    """Fuzzy-match `similar_to` titles to rows in the movie table (rapidfuzz).

    "Mission Impossible" matches several films of the franchise (up to
    `per_title`, most-voted first). Returns matched rows with a `query_title`
    column; unmatched titles are simply absent.
    """
    if not titles or movies.empty:
        return movies.iloc[0:0].assign(query_title=pd.Series(dtype=str))
    choices = [_norm_title(t) for t in movies["title"]]
    rows = []
    for title in titles:
        q = _norm_title(title)
        if not q:
            continue
        hits = process.extract(q, choices, scorer=fuzz.WRatio, limit=10, score_cutoff=MATCH_CUTOFF)
        idx = [i for _, _, i in hits]
        if not idx:
            continue
        found = movies.iloc[idx].assign(query_title=title, _score=[s for _, s, _ in hits])
        exact = found[found["title"].map(_norm_title) == q]
        found = exact if not exact.empty else found
        rows.append(found.sort_values(["_score", "vote_count"], ascending=False).head(per_title))
    if not rows:
        return movies.iloc[0:0].assign(query_title=pd.Series(dtype=str))
    return pd.concat(rows).drop(columns="_score").drop_duplicates("movie_id")


def effective_max_rating(request: ExtractedRequest):
    age_limit = (
        max_rating_for_age(request.audience.youngest_age)
        if request.audience.youngest_age is not None else None
    )
    return stricter(request.hard.max_age_rating, age_limit)


def detect_conflicts(request: ExtractedRequest, refs: pd.DataFrame) -> list[Conflict]:
    """Code-based conflict checks (source="code"). See ConflictKind for the list."""
    hard = request.hard
    out: list[Conflict] = []
    max_rating = effective_max_rating(request)

    for ref in refs.to_dict("records"):
        title, rating = ref["title"], ref.get("us_certification")
        if max_rating and not rating_allowed(rating, max_rating):
            who = (f"the youngest viewer is {request.audience.youngest_age}"
                   if request.audience.youngest_age is not None else f"you asked for {max_rating} or lower")
            out.append(Conflict(
                kind="rating_vs_audience", source="code",
                message=f"{title} is rated {rating or 'unrated'}, but {who}.",
                resolution=f"Keeping its style as a hint, but only recommending {max_rating} or lower.",
            ))
        bad = sorted(set(ref.get("genres") or []) & set(hard.exclude_genres))
        if bad:
            out.append(Conflict(
                kind="genre_vs_reference", source="code",
                message=f"{title} is {', '.join(bad)}, which you asked to exclude.",
                resolution=f"Using {title} only as a style hint; no {', '.join(bad)} movies.",
            ))

    age = request.audience.youngest_age
    if hard.max_age_rating and age is not None and max_rating != hard.max_age_rating:
        out.append(Conflict(
            kind="rating_vs_audience", source="code",
            message=f"You asked for {hard.max_age_rating}, but the youngest viewer is {age}.",
            resolution=f"Only recommending {max_rating} or lower.",
        ))

    both = sorted(set(hard.include_genres) & set(hard.exclude_genres))
    if both:
        out.append(Conflict(
            kind="genre_include_exclude", source="code",
            message=f"{', '.join(both)} was both requested and excluded.",
            resolution=f"Treating {', '.join(both)} as excluded.",
        ))
    if hard.min_year and hard.max_year and hard.min_year > hard.max_year:
        out.append(Conflict(
            kind="year_range", source="code",
            message=f"The year range {hard.min_year}-{hard.max_year} is reversed.",
            resolution=f"Using {hard.max_year}-{hard.min_year} instead.",
        ))
    return _dedupe(out)


def _dedupe(conflicts: list[Conflict]) -> list[Conflict]:
    seen, out = set(), []
    for c in conflicts:
        key = (c.kind, c.message)
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


def resolve(
    request: ExtractedRequest,
    movies: pd.DataFrame,
    tracer: Tracer,
) -> Resolution:
    """Merge LLM + code conflicts, apply the resolution policy.

    Returns the *effective* hard constraints (with max_age_rating tightened to
    `max_rating_for_age(youngest_age)` when an audience age is given), the
    de-duplicated list of conflicts to show the user, and the ids of the
    matched `similar_to` movies (excluded from results, used for retrieval).
    """
    with tracer.step("conflicts") as ev:
        refs = lookup_titles(request.soft.similar_to, movies)
        matched = set(refs["query_title"]) if not refs.empty else set()
        unmatched = [t for t in request.soft.similar_to if t not in matched]

        code = detect_conflicts(request, refs)
        # Trust code for kinds it can check; keep LLM conflicts only where code is blind
        # (unknown reference titles, or kinds code doesn't check).
        code_kinds = {c.kind for c in code}
        llm_kept = [
            c.model_copy(update={"source": "llm"}) for c in request.conflicts
            if c.kind not in code_kinds and (c.kind not in CODE_CHECKED or unmatched)
        ]
        conflicts = code + llm_kept

        hard = request.hard.model_copy(deep=True)
        hard.max_age_rating = effective_max_rating(request)
        hard.include_genres = [g for g in hard.include_genres if g not in hard.exclude_genres]
        if hard.min_year and hard.max_year and hard.min_year > hard.max_year:
            hard.min_year, hard.max_year = hard.max_year, hard.min_year

        ev.input = {"similar_to": request.soft.similar_to,
                    "llm_conflicts": [c.kind for c in request.conflicts]}
        ev.output = {
            "matched_refs": refs[["movie_id", "title", "us_certification"]].to_dict("records")
            if not refs.empty else [],
            "unmatched_titles": unmatched,
            "conflicts": [c.model_dump() for c in conflicts],
            "applied": hard.model_dump(exclude_none=True),
        }
    return Resolution(applied=hard, conflicts=conflicts,
                      reference_ids=[int(i) for i in refs["movie_id"]] if not refs.empty else [],
                      unmatched_titles=unmatched)
