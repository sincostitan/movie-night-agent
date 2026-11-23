"""Shared fixtures: a tiny hand-made movie table and chunk set.

Tests never need TMDB, the embedding model or a real LLM.
"""

from __future__ import annotations

import pandas as pd
import pytest

from agent import llm as _llm


@pytest.fixture
def movies() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"movie_id": 1, "title": "Mission: Impossible - Fallout", "year": 2018,
             "genres": ["Action", "Adventure", "Thriller"], "runtime_min": 147,
             "us_certification": "PG-13", "overview": "Ethan Hunt races against time."},
            {"movie_id": 2, "title": "John Wick", "year": 2014,
             "genres": ["Action", "Thriller"], "runtime_min": 101,
             "us_certification": "R", "overview": "A retired hitman seeks vengeance."},
            {"movie_id": 3, "title": "Harry Potter and the Philosopher's Stone", "year": 2001,
             "genres": ["Adventure", "Fantasy"], "runtime_min": 152,
             "us_certification": "PG", "overview": "A boy learns he is a wizard."},
            {"movie_id": 4, "title": "Top Gun: Maverick", "year": 2022,
             "genres": ["Action", "Drama"], "runtime_min": 131,
             "us_certification": "PG-13", "overview": "Maverick trains a new squad."},
            {"movie_id": 5, "title": "Speed", "year": 1994,
             "genres": ["Action", "Thriller"], "runtime_min": 116,
             "us_certification": "R", "overview": "A bus that cannot slow down."},
            {"movie_id": 6, "title": "Unrated Action Film", "year": 2020,
             "genres": ["Action"], "runtime_min": 95,
             "us_certification": None, "overview": "No US rating."},
        ]
    )


@pytest.fixture
def chunks() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"chunk_id": "o_4", "movie_id": 4, "source": "overview", "review_id": None,
             "review_author": None, "text": "Maverick trains a new squad."},
            {"chunk_id": "r_abc_0", "movie_id": 4, "source": "review", "review_id": "abc",
             "review_author": "critic1",
             "text": "The flight sequences are the most thrilling I have seen in years."},
        ]
    )


@pytest.fixture
def fake_http(monkeypatch):
    """Queue responses for requests.post; records request bodies and sleeps."""
    state = {"queue": [], "bodies": [], "sleeps": []}

    def post(url, json=None, headers=None, timeout=None):
        state["bodies"].append(json)
        return state["queue"].pop(0)

    monkeypatch.setattr(_llm.requests, "post", post)
    monkeypatch.setattr(_llm.time, "sleep", lambda s: state["sleeps"].append(s))
    return state
