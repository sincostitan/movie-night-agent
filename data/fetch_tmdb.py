"""One-off: download ~3,000 movies from TMDB and cache them as parquet.

    python -m data.fetch_tmdb --n 3000

Never called at request time. Raw JSON responses are cached in data/raw/ so a
crashed run resumes without re-downloading.

Plan:
  1. /discover/movie?sort_by=vote_count.desc&vote_count.gte=500 (20 per page)
     -> movie ids. Sorting by vote count (not /popular) gives well-known films,
     which are the ones most likely to have reviews.
  2. For each id: /movie/{id}?append_to_response=release_dates,reviews,keywords
     (one request per movie: details + US certification + first review page).
  3. US certification = first non-empty certification for iso_3166_1 == "US",
     preferring release type 3 (theatrical). Missing -> None.
  4. Write movies.parquet and reviews.parquet, print coverage stats
     (% with runtime, % with US certification, % with >= 1 review).

Output schemas:
  data/movies.parquet
      movie_id:int, title:str, original_title:str, year:int|None,
      release_date:str, genres:list[str], runtime_min:int|None,
      us_certification:str|None, overview:str, keywords:list[str],
      vote_average:float, vote_count:int, popularity:float,
      original_language:str, poster_path:str|None, n_reviews:int
  data/reviews.parquet
      review_id:str, movie_id:int, author:str, author_rating:float|None,
      content:str, url:str, created_at:str
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential
from tqdm import tqdm

API_BASE = "https://api.themoviedb.org/3"
RAW_DIR = Path("data/raw")
OUT_DIR = Path("data")
VALID_RATINGS = {"G", "PG", "PG-13", "R", "NC-17"}

_session = requests.Session()


def _retryable(exc: BaseException) -> bool:
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        return exc.response.status_code == 429 or exc.response.status_code >= 500
    return isinstance(exc, (requests.ConnectionError, requests.Timeout))


@retry(retry=retry_if_exception(_retryable), stop=stop_after_attempt(6),
       wait=wait_exponential(multiplier=0.5, max=20), reraise=True)
def _get(path: str, params: dict) -> dict:
    key = os.getenv("TMDB_API_KEY", "").strip()
    if not key:
        sys.exit("TMDB_API_KEY is missing from .env")
    r = _session.get(f"{API_BASE}{path}", params={**params, "api_key": key}, timeout=30)
    r.raise_for_status()
    return r.json()


def get_json(path: str, params: dict | None = None, cache_name: str | None = None) -> dict:
    """GET with the TMDB_API_KEY from .env, retry with backoff on 429/5xx,
    and cache the response under RAW_DIR."""
    cache = RAW_DIR / cache_name if cache_name else None
    if cache and cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    data = _get(path, params or {})
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(data), encoding="utf-8")
    return data


def discover_ids(n: int, min_votes: int = 500) -> list[int]:
    ids: list[int] = []
    page = 1
    while len(ids) < n and page <= 500:
        data = get_json(
            "/discover/movie",
            {"sort_by": "vote_count.desc", "vote_count.gte": min_votes, "include_adult": "false",
             "language": "en-US", "page": page},
            cache_name=f"discover_v{min_votes}_p{page}.json",
        )
        ids += [m["id"] for m in data.get("results", [])]
        if page >= data.get("total_pages", 0):
            break
        page += 1
    seen: set[int] = set()
    unique = [i for i in ids if not (i in seen or seen.add(i))]
    return unique[:n]


def fetch_movie(movie_id: int) -> dict:
    return get_json(
        f"/movie/{movie_id}",
        {"append_to_response": "release_dates,reviews,keywords", "language": "en-US"},
        cache_name=f"movie_{movie_id}.json",
    )


def us_certification(release_dates: dict) -> str | None:
    for country in (release_dates or {}).get("results", []):
        if country.get("iso_3166_1") != "US":
            continue
        dates = sorted(country.get("release_dates", []), key=lambda d: d.get("type") != 3)
        for d in dates:
            cert = (d.get("certification") or "").strip().upper()
            if cert in VALID_RATINGS:
                return cert
    return None


def to_tables(raw_movies: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Flatten raw responses into (movies, reviews) DataFrames."""
    movies, reviews = [], []
    for m in raw_movies:
        revs = m.get("reviews", {}).get("results", [])
        date = m.get("release_date") or ""
        movies.append({
            "movie_id": m["id"],
            "title": m.get("title", ""),
            "original_title": m.get("original_title", ""),
            "year": int(date[:4]) if date[:4].isdigit() else None,
            "release_date": date,
            "genres": [g["name"] for g in m.get("genres", [])],
            "runtime_min": m.get("runtime") or None,
            "us_certification": us_certification(m.get("release_dates", {})),
            "overview": m.get("overview") or "",
            "keywords": [k["name"] for k in m.get("keywords", {}).get("keywords", [])],
            "vote_average": float(m.get("vote_average") or 0),
            "vote_count": int(m.get("vote_count") or 0),
            "popularity": float(m.get("popularity") or 0),
            "original_language": m.get("original_language", ""),
            "poster_path": m.get("poster_path"),
            "n_reviews": len(revs),
        })
        for r in revs:
            reviews.append({
                "review_id": r["id"],
                "movie_id": m["id"],
                "author": r.get("author", ""),
                "author_rating": (r.get("author_details") or {}).get("rating"),
                "content": r.get("content", ""),
                "url": r.get("url", ""),
                "created_at": r.get("created_at", ""),
            })
    movies_df = pd.DataFrame(movies)
    movies_df["year"] = movies_df["year"].astype("Int64")
    movies_df["runtime_min"] = movies_df["runtime_min"].astype("Int64")
    return movies_df, pd.DataFrame(reviews)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download movies from TMDB into data/*.parquet")
    parser.add_argument("--n", type=int, default=3000)
    parser.add_argument("--min-votes", type=int, default=500)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    load_dotenv()

    ids = discover_ids(args.n, args.min_votes)
    print(f"discovered {len(ids)} movie ids")
    with ThreadPoolExecutor(args.workers) as pool:
        raw = list(tqdm(pool.map(fetch_movie, ids), total=len(ids), desc="movies"))

    movies, reviews = to_tables(raw)
    OUT_DIR.mkdir(exist_ok=True)
    movies.to_parquet(OUT_DIR / "movies.parquet", index=False)
    reviews.to_parquet(OUT_DIR / "reviews.parquet", index=False)

    n = len(movies)
    print(f"\nwrote {n} movies, {len(reviews)} reviews")
    print(f"  with runtime:          {movies.runtime_min.notna().mean():.0%}")
    print(f"  with US certification: {movies.us_certification.notna().mean():.0%}")
    print(f"  with >= 1 review:      {(movies.n_reviews > 0).mean():.0%}")
    print(f"  years: {movies.year.min()}-{movies.year.max()}")


if __name__ == "__main__":
    main()
