"""Step 6 — check every pick in code. Nothing reaches the user unverified.

Checks per pick (names match `CheckName`):
    in_shortlist   movie_id is one of the candidates given to LLM call 2
    passes_hard    filter.violations(movie, applied_constraints) == []
    quote_found    normalised quote is a substring of a *review* snippet of this
                   movie that was shown to the LLM, and has >= MIN_QUOTE_WORDS words.
                   If the LLM cited the wrong chunk id of the same movie but the
                   quote is in another of its snippets, the pick passes and
                   `quote_chunk_id` is corrected.
    not_seen       movie_id not in memory.seen_ids / rejected_ids
    not_duplicate  movie_id not already picked earlier in the list
"""

from __future__ import annotations

import re
import unicodedata

import pandas as pd

from agent.filter import violations
from agent.memory import SessionMemory
from agent.schemas import Candidate, ChooseOutput, HardConstraints, PickCheck, VerificationReport
from agent.trace import Tracer

MIN_QUOTE_WORDS = 5
MIN_VALID_PICKS = 2

_TRANSLATE = str.maketrans({
    "‘": "'", "’": "'", "‛": "'", "′": "'",
    "“": '"', "”": '"', "‟": '"', "″": '"',
    "–": "-", "—": "-", "−": "-", " ": " ", "…": "...",
})


def normalise(text: str) -> str:
    """Lowercase, unify quotes/dashes, collapse whitespace, strip ellipses and
    surrounding quote marks / punctuation at the ends."""
    text = unicodedata.normalize("NFKC", text).translate(_TRANSLATE).lower()
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"^(\.\.\.|[\"'\s])+|(\.\.\.|[\"'\s])+$", "", text)
    return text.strip(" .,;:!?")


def quote_in_text(quote: str, text: str) -> bool:
    """True if `quote` appears verbatim in `text` after normalisation."""
    q = normalise(quote)
    return bool(q) and q in normalise(text)


def verify(
    output: ChooseOutput,
    candidates: list[Candidate],
    movies: pd.DataFrame,
    applied: HardConstraints,
    tracer: Tracer,
    memory: SessionMemory | None = None,
    attempt: int = 0,
) -> VerificationReport:
    """Run all checks on every pick and log the report."""
    with tracer.step("verify", attempt=attempt) as ev:
        by_id = {c.movie_id: c for c in candidates}
        table = movies.set_index("movie_id")
        excluded = memory.exclude_ids() if memory else set()
        checks: list[PickCheck] = []
        picked: set[int] = set()

        for pick in output.picks:
            failed, details = [], []
            cand = by_id.get(pick.movie_id)
            if cand is None:
                failed.append("in_shortlist")
                details.append(f"movie_id {pick.movie_id} is not in the shortlist; use an id from the list")
            if pick.movie_id in table.index:
                v = violations(table.loc[pick.movie_id].to_dict(), applied)
                if v:
                    failed.append("passes_hard")
                    details.append("breaks rules: " + "; ".join(v))
            elif cand is None:
                failed.append("passes_hard")
                details.append("movie not in database")

            if cand is not None:
                if len(normalise(pick.quote).split()) < MIN_QUOTE_WORDS:
                    failed.append("quote_found")
                    details.append(f"quote is shorter than {MIN_QUOTE_WORDS} words")
                else:
                    reviews = [s for s in cand.snippets if s.source == "review"]
                    cited = next((s for s in reviews if s.chunk_id == pick.quote_chunk_id), None)
                    if cited is not None and quote_in_text(pick.quote, cited.text):
                        pass
                    else:
                        other = next((s for s in reviews if quote_in_text(pick.quote, s.text)), None)
                        if other is not None:
                            details.append(f"quote_chunk_id corrected {pick.quote_chunk_id} -> {other.chunk_id}")
                            pick.quote_chunk_id = other.chunk_id
                        else:
                            failed.append("quote_found")
                            details.append(f'quote "{pick.quote[:80]}" is not copied exactly from a review snippet of this movie')
            if pick.movie_id in excluded:
                failed.append("not_seen")
                details.append("user already saw or rejected this movie")
            if pick.movie_id in picked:
                failed.append("not_duplicate")
                details.append("picked twice")
            picked.add(pick.movie_id)
            checks.append(PickCheck(pick=pick, failed_checks=failed, details=details))

        report = VerificationReport(checks=checks)
        ev.input = {"n_picks": len(output.picks)}
        ev.output = {
            "passed": [p.movie_id for p in report.passed],
            "failed": [{"movie_id": c.pick.movie_id, "title": c.pick.title,
                        "failed_checks": c.failed_checks, "details": c.details} for c in report.failed],
        }
    return report
