"""Metric definitions. Each is documented here and in docs/ARCHITECTURE.md
so the report can cite them exactly.

Per-request inputs: the EvalCase, the system's picks, and its Trace.

Headline
  constraint_violation_rate = (# picks breaking >= 1 GOLD hard constraint) / (# picks)
      Uses agent.filter.violations(movie_row, case.gold.hard).
      Picks that only pass because of a disclosed relaxation are counted
      separately as `disclosed_relaxation_rate` (not hidden, not a violation).

Hallucination
  title_hallucination_rate  = picks that can't be matched to a real movie / # picks
      Matched by fuzzy title + year against movies.parquet, then (eval-time
      only, cached) a TMDB search for titles outside our catalogue.
  quote_hallucination_rate  = picks whose quote is not found in any stored
      review of that movie / # picks

Quality
  relevance_mean            = mean LLM-judge score 1-5 (eval/judge.py)
  conflict_recall           = expected conflicts detected / expected conflicts
  outcome_accuracy          = requests whose status matches gold.expected_outcome
  extraction_field_accuracy = share of gold hard fields the extractor got exactly right

Cost
  retry_rate, llm_calls, input_tokens, output_tokens, latency_ms (mean, p50, p95)
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

from agent.filter import violations
from agent.schemas import HardConstraints
from agent.trace import Trace
from agent.verify import quote_in_text
from data.build_index import clean_review
from eval.dataset import EvalCase

CACHE_DIR = Path("eval/cache")
HARD_FIELDS = ["include_genres", "exclude_genres", "max_runtime_min", "min_year", "max_year",
               "max_age_rating"]
OUTCOME_OK = {
    "recommend": {"ok", "relaxed"},
    "relax_and_disclose": {"relaxed"},
    "no_results": {"no_results", "partial"},  # honest "only one / none found"
}


@dataclass
class PickRecord:
    """One recommended movie, normalised across agent and baseline."""

    request_id: str
    system: str
    turn: int
    title: str
    year: int | None
    movie_id: int | None        # None if not matched to a real movie
    real_movie: bool            # False = hallucinated title
    in_catalogue: bool
    quote: str
    quote_found: bool
    gold_violations: list[str]
    relaxed_only: bool          # violates gold, passes applied constraints, and was disclosed
    relevance: float | None = None
    judge_rationale: str = ""


def _norm(t: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", str(t).lower()).strip()


@dataclass
class Catalogue:
    """Ground truth for metrics: our movie table + reviews, and a cached TMDB
    lookup for movies outside it (baseline picks)."""

    movies: pd.DataFrame
    reviews: pd.DataFrame
    use_tmdb: bool = True
    _external: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.movies = self.movies.reset_index(drop=True)
        self._titles = [_norm(t) for t in self.movies.title]
        self._by_id = self.movies.set_index("movie_id")
        self._reviews = {
            int(mid): [clean_review(c) for c in grp.content]
            for mid, grp in self.reviews.groupby("movie_id")
        }
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache = CACHE_DIR / "external_movies.json"
        self._external = json.loads(cache.read_text()) if cache.exists() else {}

    @classmethod
    def load(cls, data_dir: Path = Path("data"), use_tmdb: bool = True) -> "Catalogue":
        from agent.orchestrator import load_movies

        return cls(load_movies(data_dir / "movies.parquet"),
                   pd.read_parquet(data_dir / "reviews.parquet"), use_tmdb)

    def row(self, movie_id: int) -> dict | None:
        if movie_id in self._by_id.index:
            return {"movie_id": movie_id, **self._by_id.loc[movie_id].to_dict()}
        ext = self._external.get(str(movie_id))
        return ext["movie"] if ext else None

    def review_texts(self, movie_id: int) -> list[str]:
        if movie_id in self._reviews:
            return self._reviews[movie_id]
        ext = self._external.get(str(movie_id))
        return ext["reviews"] if ext else []

    def match_title(self, title: str, year: int | None) -> int | None:
        """Fuzzy title(+year) match into the catalogue, else (cached) TMDB search."""
        hits = process.extract(_norm(title), self._titles, scorer=fuzz.ratio, limit=5, score_cutoff=90)
        for _, _, i in hits:
            row = self.movies.iloc[i]
            if year is None or pd.isna(row.year) or abs(int(row.year) - int(year)) <= 1:
                return int(row.movie_id)
        return self._search_tmdb(title, year) if self.use_tmdb else None

    def _search_tmdb(self, title: str, year: int | None) -> int | None:
        key = f"search::{_norm(title)}::{year}"
        if key in self._external:
            return self._external[key]
        from data.fetch_tmdb import fetch_movie, get_json, to_tables

        params = {"query": title, "include_adult": "false"}
        if year:
            params["year"] = year
        try:
            res = get_json("/search/movie", params).get("results", [])
            if not res and year:
                res = get_json("/search/movie", {"query": title}).get("results", [])
        except Exception:  # noqa: BLE001 - offline: treat as unknown, don't crash the eval
            return None
        best = next((r for r in res if fuzz.ratio(_norm(r.get("title", "")), _norm(title)) >= 85), None)
        movie_id = None
        if best:
            movie_id = int(best["id"])
            movies, reviews = to_tables([fetch_movie(movie_id)])
            row = movies.iloc[0].to_dict()
            row = {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in row.items()}
            row = {k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}
            self._external[str(movie_id)] = {
                "movie": row,
                "reviews": [clean_review(c) for c in reviews.get("content", pd.Series(dtype=str))],
            }
        self._external[key] = movie_id
        (CACHE_DIR / "external_movies.json").write_text(json.dumps(self._external, default=str))
        return movie_id

    def quote_found(self, movie_id: int | None, quote: str) -> bool:
        if movie_id is None or len(quote.split()) < 3:
            return False
        return any(quote_in_text(quote, text) for text in self.review_texts(movie_id))


def make_record(cat: Catalogue, case: EvalCase, system: str, turn: int, title: str,
                year: int | None, movie_id: int | None, quote: str,
                applied: HardConstraints | None = None, disclosed_relaxation: bool = False) -> PickRecord:
    if movie_id is None or cat.row(movie_id) is None:
        movie_id = cat.match_title(title, year)
    row = cat.row(movie_id) if movie_id is not None else None
    gold_v = violations(row, case.gold.hard) if row else []
    relaxed_only = bool(gold_v and disclosed_relaxation and applied is not None and not violations(row, applied))
    return PickRecord(
        request_id=case.id, system=system, turn=turn, title=title,
        year=year if year is not None else (row or {}).get("year"),
        movie_id=movie_id, real_movie=row is not None,
        in_catalogue=movie_id is not None and movie_id in cat._by_id.index,
        quote=quote, quote_found=cat.quote_found(movie_id, quote),
        gold_violations=gold_v, relaxed_only=relaxed_only,
    )


def extraction_accuracy(applied: dict | None, gold: HardConstraints) -> float | None:
    """Share of the 6 hard fields where the agent's effective constraints equal gold."""
    if applied is None:
        return None
    pred = HardConstraints.model_validate(applied)
    hits = 0
    for f in HARD_FIELDS:
        a, g = getattr(pred, f), getattr(gold, f)
        hits += (set(a) == set(g)) if isinstance(g, list) else (a == g)
    return hits / len(HARD_FIELDS)


def score_request(case: EvalCase, system: str, picks: list[PickRecord], traces: list[Trace],
                  status: str, detected_conflicts: list[str], applied_first: dict | None,
                  followup_ok: bool | None) -> dict:
    """Per-request metric row (one row per system per case)."""
    first = traces[0].totals if traces else None
    n = len(picks)
    expected = set(case.gold.expected_conflicts)
    rel = [p.relevance for p in picks if p.relevance is not None]
    return {
        "system": system,
        "id": case.id,
        "category": case.category,
        "status": status,
        "expected_outcome": case.gold.expected_outcome,
        "outcome_correct": status in OUTCOME_OK[case.gold.expected_outcome],
        "n_picks": n,
        "n_violating": sum(1 for p in picks if p.gold_violations and not p.relaxed_only),
        "n_relaxed_only": sum(1 for p in picks if p.relaxed_only),
        "n_title_halluc": sum(1 for p in picks if not p.real_movie),
        "n_quote_halluc": sum(1 for p in picks if not p.quote_found),
        "relevance_mean": float(np.mean(rel)) if rel else None,
        "conflicts_expected": len(expected),
        "conflicts_found": len(expected & set(detected_conflicts)) if system != "baseline" else None,
        "false_conflicts": (len(set(detected_conflicts) - expected) if system != "baseline" else None),
        "extraction_acc": extraction_accuracy(applied_first, case.gold.hard) if system != "baseline" else None,
        "followup_ok": followup_ok,
        "llm_calls": sum(t.totals.llm_calls for t in traces),
        "input_tokens": sum(t.totals.input_tokens for t in traces),
        "output_tokens": sum(t.totals.output_tokens for t in traces),
        "latency_ms": first.latency_ms if first else None,
        "retries": first.retries if first else 0,
    }


def aggregate(rows: pd.DataFrame) -> pd.DataFrame:
    """Summary table: one row per system, one column per metric."""
    out = []
    for system, g in rows.groupby("system", sort=False):
        picks = g.n_picks.sum()
        cexp = g.conflicts_expected.sum()

        def rate(col: str) -> float:
            return round(g[col].sum() / picks, 3) if picks else float("nan")

        out.append({
            "system": system,
            "requests": len(g),
            "picks": int(picks),
            "violation_rate": rate("n_violating"),
            "disclosed_relaxation_rate": rate("n_relaxed_only"),
            "title_halluc_rate": rate("n_title_halluc"),
            "quote_halluc_rate": rate("n_quote_halluc"),
            "relevance_mean": round(g.relevance_mean.dropna().mean(), 2) if g.relevance_mean.notna().any() else None,
            "outcome_accuracy": round(g.outcome_correct.mean(), 3),
            "conflict_recall": (round(g.conflicts_found.sum() / cexp, 3)
                                if cexp and g.conflicts_found.notna().any() else None),
            "extraction_acc": round(g.extraction_acc.dropna().mean(), 3) if g.extraction_acc.notna().any() else None,
            "followup_ok_rate": round(g.followup_ok.dropna().astype(float).mean(), 3) if g.followup_ok.notna().any() else None,
            "retry_rate": round((g.retries > 0).mean(), 3),
            "llm_calls_mean": round(g.llm_calls.mean(), 2),
            "tokens_mean": int((g.input_tokens + g.output_tokens).mean()),
            "latency_p50_s": round(g.latency_ms.median() / 1000, 1),
            "latency_p95_s": round(g.latency_ms.quantile(0.95) / 1000, 1),
        })
    return pd.DataFrame(out)


def records_frame(records: list[PickRecord]) -> pd.DataFrame:
    return pd.DataFrame([asdict(r) for r in records])
