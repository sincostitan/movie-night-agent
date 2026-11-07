"""US certification ordering and the age -> max rating policy.

Kept tiny and pure so it can be unit-tested exhaustively. The age table is a
simple product rule, not an MPA rule: if a minor is watching, nothing rated R
or NC-17 (no explicit sex, no heavy violence). Milder "not too violent"
wishes are handled softly through `soft.avoid`, not here.
"""

from __future__ import annotations

from agent.schemas import USRating

RATING_ORDER: list[USRating] = ["G", "PG", "PG-13", "R", "NC-17"]

# youngest viewer age (inclusive lower bound) -> highest allowed rating.
# None = no limit (adults only).
AGE_TO_MAX_RATING: list[tuple[int, USRating | None]] = [
    (0, "PG"),      # young kids: family movies
    (10, "PG-13"),  # older kids / teens: no R-rated content
    (17, None),     # adults: no limit unless the user asks for one
]


def rating_rank(rating: str | None) -> int | None:
    """Position of `rating` in RATING_ORDER, or None if unrated/unknown (e.g. "NR", "")."""
    if not rating:
        return None
    rating = rating.strip().upper()
    return RATING_ORDER.index(rating) if rating in RATING_ORDER else None


def max_rating_for_age(age: int) -> USRating | None:
    """Highest rating allowed when the youngest viewer is `age` years old (None = no limit)."""
    allowed: USRating | None = AGE_TO_MAX_RATING[0][1]
    for min_age, rating in AGE_TO_MAX_RATING:
        if age >= min_age:
            allowed = rating
    return allowed


def stricter(a: USRating | None, b: USRating | None) -> USRating | None:
    """The more restrictive of two max ratings (None means 'no limit')."""
    if a is None:
        return b
    if b is None:
        return a
    return a if RATING_ORDER.index(a) <= RATING_ORDER.index(b) else b


def rating_allowed(movie_rating: str | None, max_rating: USRating | None) -> bool:
    """True if a movie with `movie_rating` may be shown under `max_rating`.

    Unrated movies are NOT allowed when a limit is set (conservative default).
    """
    if max_rating is None:
        return True
    rank = rating_rank(movie_rating)
    return rank is not None and rank <= RATING_ORDER.index(max_rating)
