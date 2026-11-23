"""Shared data contracts for the whole pipeline.

Every LLM output is parsed into one of these models before any other code
touches it. If parsing fails, the step fails (and is retried / logged) — we
never pass raw LLM text downstream.

These models are the single source of truth for the JSON schemas shown in
docs/ARCHITECTURE.md. Change them here first, then update the doc.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

# --------------------------------------------------------------------------- #
# Vocabularies
# --------------------------------------------------------------------------- #

# TMDB movie genre names (https://api.themoviedb.org/3/genre/movie/list).
Genre = Literal[
    "Action", "Adventure", "Animation", "Comedy", "Crime", "Documentary",
    "Drama", "Family", "Fantasy", "History", "Horror", "Music", "Mystery",
    "Romance", "Science Fiction", "TV Movie", "Thriller", "War", "Western",
]

# US (MPA) certifications, ordered from least to most restrictive.
# Movies with no US certification are stored as None ("unrated").
USRating = Literal["G", "PG", "PG-13", "R", "NC-17"]

ConflictKind = Literal[
    "rating_vs_audience",   # e.g. similar_to "John Wick" (R) but youngest viewer is 12
    "genre_vs_reference",   # e.g. exclude Fantasy but similar_to "Harry Potter"
    "genre_include_exclude",  # same genre both included and excluded
    "year_range",           # min_year > max_year, or reference movie outside range
    "runtime_vs_reference", # reference movies are all longer than max_runtime_min
    "other",
]


# --------------------------------------------------------------------------- #
# Step 1 — Extract (LLM call 1 output)
# --------------------------------------------------------------------------- #

class HardConstraints(BaseModel):
    """Rules every recommended movie MUST satisfy. Checked in code only."""

    include_genres: list[Genre] = Field(
        default_factory=list,
        description="Movie must have AT LEAST ONE of these genres. Empty = no rule.",
    )
    exclude_genres: list[Genre] = Field(
        default_factory=list,
        description="Movie must have NONE of these genres.",
    )
    max_runtime_min: int | None = Field(None, ge=1, le=400)
    min_year: int | None = Field(None, ge=1900, le=2100)
    max_year: int | None = Field(None, ge=1900, le=2100)
    max_age_rating: USRating | None = Field(
        None,
        description="Highest allowed US certification. Unrated movies fail when this is set.",
    )


class SoftPreferences(BaseModel):
    """Things that should influence ranking but never exclude a movie."""

    mood: list[str] = Field(default_factory=list, description='e.g. ["exciting", "not boring"]')
    similar_to: list[str] = Field(default_factory=list, description="Movie titles the user likes.")
    description: str = Field("", description="Free-text summary of what the user wants.")
    avoid: list[str] = Field(
        default_factory=list,
        description='Soft negatives, e.g. ["too violent"] from feedback. Used in ranking/choice only.',
    )


class Audience(BaseModel):
    youngest_age: int | None = Field(None, ge=0, le=120)


class Conflict(BaseModel):
    kind: ConflictKind
    message: str = Field(description="One sentence explaining the conflict to the user.")
    resolution: str = Field(description="What the agent will do about it.")
    source: Literal["llm", "code"] = "llm"


class ExtractedRequest(BaseModel):
    """Output schema of LLM call 1 (agent/extract.py)."""

    intent: Literal["recommend", "chat"] = Field(
        "recommend",
        description='"chat" only when the message is not asking for a movie at all (greeting, '
                    'thanks, unrelated question). Vague requests like "surprise me" are "recommend".',
    )
    reply: str = Field("", description='Only for intent "chat": 1-2 friendly sentences that answer '
                                       "and invite a movie request.")
    seen_titles: list[str] = Field(
        default_factory=list,
        description="Movies the user says in THIS message they have already seen or watched.",
    )
    hard: HardConstraints = Field(default_factory=HardConstraints)
    soft: SoftPreferences = Field(default_factory=SoftPreferences)
    audience: Audience = Field(default_factory=Audience)
    conflicts: list[Conflict] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Steps 3-4 — Filter + retrieve
# --------------------------------------------------------------------------- #

class Snippet(BaseModel):
    """One retrieved text chunk (overview or part of a review)."""

    chunk_id: str
    source: Literal["overview", "review"]
    text: str
    score: float
    review_author: str | None = None


class Candidate(BaseModel):
    """One shortlisted movie as shown to LLM call 2."""

    movie_id: int
    title: str
    year: int | None
    genres: list[str]
    runtime_min: int | None
    us_certification: str | None
    overview: str
    score: float = Field(description="Aggregated similarity score used for ranking.")
    snippets: list[Snippet] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Step 5 — Choose and explain (LLM call 2 output)
# --------------------------------------------------------------------------- #

class Pick(BaseModel):
    movie_id: int = Field(description="Must be the movie_id of a shortlist candidate.")
    title: str
    reason: str = Field(description="1-3 sentences, why this fits the request.")
    quote: str = Field(description="Verbatim text copied from one of the candidate's review snippets.")
    quote_chunk_id: str = Field(description="chunk_id of the snippet the quote was copied from.")


class ChooseOutput(BaseModel):
    """Output schema of LLM call 2 (agent/choose.py)."""

    picks: list[Pick] = Field(min_length=1, max_length=3)


# --------------------------------------------------------------------------- #
# Step 6 — Verify
# --------------------------------------------------------------------------- #

CheckName = Literal[
    "in_shortlist", "passes_hard", "quote_found", "not_seen", "not_duplicate",
]


class PickCheck(BaseModel):
    pick: Pick
    failed_checks: list[CheckName] = Field(default_factory=list)
    details: list[str] = Field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.failed_checks


class VerificationReport(BaseModel):
    checks: list[PickCheck]

    @property
    def passed(self) -> list[Pick]:
        return [c.pick for c in self.checks if c.ok]

    @property
    def failed(self) -> list[PickCheck]:
        return [c for c in self.checks if not c.ok]


class Relaxation(BaseModel):
    """One constraint loosened by the retry loop. Always shown to the user."""

    field: Literal["max_runtime_min", "min_year", "max_year", "include_genres"]
    before: int | list[str] | None
    after: int | list[str] | None
    message: str


# --------------------------------------------------------------------------- #
# Final result
# --------------------------------------------------------------------------- #

Status = Literal["ok", "relaxed", "partial", "no_results", "error", "chat"]  # chat = no movie request


class AgentResult(BaseModel):
    status: Status
    picks: list[Pick] = Field(default_factory=list)
    message: str = Field("", description="User-facing text: conflicts, relaxations, apologies.")
    request: ExtractedRequest | None = Field(None, description="Constraints as extracted (before relaxation).")
    applied: HardConstraints | None = Field(None, description="Constraints actually enforced (after relaxation).")
    conflicts: list[Conflict] = Field(default_factory=list)
    relaxations: list[Relaxation] = Field(default_factory=list)
    trace_id: str = ""

    @model_validator(mode="after")
    def _ok_needs_picks(self) -> "AgentResult":
        if self.status in ("ok", "relaxed") and len(self.picks) < 2:
            raise ValueError(f"status={self.status!r} requires at least 2 verified picks")
        return self
