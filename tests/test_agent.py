"""End-to-end agent loop with a fake LLM, a fake embedder and a tiny index."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from agent.llm import FakeLLM
from agent.orchestrator import AgentConfig, MovieAgent, new_memory
from agent.relax import next_action, relax_once
from agent.retrieve import ChunkIndex
from agent.schemas import HardConstraints

REVIEWS = {
    4: "The flight sequences are the most thrilling I have seen in years. Tom Cruise is great.",
    7: "A clever time loop makes every battle feel fresh and exciting. Emily Blunt steals the show.",
    8: "Pure heist fun from start to finish with a great cast. Never boring for a second.",
    2: "Keanu Reeves delivers relentless, brutal action in this revenge story.",
}


class FakeEmbedder:
    def encode(self, texts):
        out = []
        for t in texts:
            seed = int(hashlib.md5(t.encode()).hexdigest()[:8], 16)
            v = np.random.default_rng(seed).normal(size=16).astype(np.float32)
            out.append(v / np.linalg.norm(v))
        return np.vstack(out)


@pytest.fixture
def agent(movies) -> MovieAgent:
    extra = pd.DataFrame([
        {"movie_id": 7, "title": "Edge of Tomorrow", "year": 2014, "genres": ["Action", "Science Fiction"],
         "runtime_min": 113, "us_certification": "PG-13", "overview": "A soldier relives the same day."},
        {"movie_id": 8, "title": "Ocean's Eleven", "year": 2001, "genres": ["Crime", "Thriller"],
         "runtime_min": 116, "us_certification": "PG-13", "overview": "A crew plans a casino heist."},
    ])
    table = pd.concat([movies, extra], ignore_index=True)
    table["vote_count"] = 1000
    table["keywords"] = [[] for _ in range(len(table))]
    rows = [{"chunk_id": f"o_{m}", "movie_id": m, "source": "overview", "review_id": None,
             "review_author": None, "text": o} for m, o in zip(table.movie_id, table.overview)]
    rows += [{"chunk_id": f"r_x{m}_0", "movie_id": m, "source": "review", "review_id": f"x{m}",
              "review_author": "critic", "text": t} for m, t in REVIEWS.items()]
    chunks = pd.DataFrame(rows)
    index = ChunkIndex(chunks, FakeEmbedder().encode(chunks.text.tolist()))
    return MovieAgent(table, index, FakeEmbedder(), FakeLLM(),
                      AgentConfig(trace_dir=None, shortlist_k=10))


EXTRACT = json.dumps({
    "hard": {"exclude_genres": ["Fantasy"], "max_runtime_min": 130, "min_year": 2000},
    "soft": {"mood": ["exciting"], "similar_to": ["Mission Impossible", "John Wick"],
             "description": "exciting action for a parent and a 12 year old"},
    "audience": {"youngest_age": 12},
})


def pick(mid, title, quote):
    return {"movie_id": mid, "title": title, "reason": "fits", "quote": quote,
            "quote_chunk_id": f"r_x{mid}_0"}


GOOD = json.dumps({"picks": [
    pick(7, "Edge of Tomorrow", "every battle feel fresh and exciting"),
    pick(8, "Ocean's Eleven", "Pure heist fun from start to finish"),
]})


def test_happy_path(agent):
    agent.llm.responses = [EXTRACT, GOOD]
    result, trace = agent.recommend("prompt", new_memory())
    assert result.status == "ok"
    assert {p.movie_id for p in result.picks} == {7, 8}
    assert result.applied.max_age_rating == "PG-13"           # derived from age 12
    assert any(c.kind == "rating_vs_audience" and c.source == "code" for c in result.conflicts)
    assert trace.totals.llm_calls == 2
    steps = [e.step for e in trace.events]
    assert steps[:6] == ["extract", "conflicts", "filter", "retrieve", "choose", "verify"]


def test_titles_come_from_catalogue_not_llm(agent):
    with_years = json.dumps({"picks": [
        pick(7, "Edge of Tomorrow (2014)", "every battle feel fresh and exciting"),
        pick(8, "Oceans 11", "Pure heist fun from start to finish"),
    ]})
    agent.llm.responses = [EXTRACT, with_years]
    result, _ = agent.recommend("prompt", new_memory())
    assert [p.title for p in result.picks] == ["Edge of Tomorrow", "Ocean's Eleven"]


def test_bad_quote_triggers_rechoose(agent):
    bad = json.dumps({"picks": [
        pick(7, "Edge of Tomorrow", "the best time travel movie ever made, truly"),  # invented
        pick(8, "Ocean's Eleven", "Pure heist fun from start to finish"),
    ]})
    agent.llm.responses = [EXTRACT, bad, GOOD]
    result, trace = agent.recommend("prompt", new_memory())
    assert result.status == "ok"
    assert trace.totals.llm_calls == 3
    assert [e.output.get("action") for e in trace.events if e.step == "relax"] == ["rechoose"]
    # the retry prompt told the model what was wrong
    assert "not copied exactly" in agent.llm.calls[-1][0]


def test_r_rated_and_seen_movies_never_returned(agent):
    sneaky = json.dumps({"picks": [
        pick(2, "John Wick", "relentless, brutal action in this revenge story"),   # R + reference
        pick(7, "Edge of Tomorrow", "every battle feel fresh and exciting"),
    ]})
    memory = new_memory()
    memory.seen_ids.add(8)
    agent.llm.responses = [EXTRACT, sneaky, sneaky, sneaky]
    result, _ = agent.recommend("prompt", memory)
    ids = {p.movie_id for p in result.picks}
    assert 2 not in ids and 8 not in ids
    assert result.status in ("partial", "relaxed")


def test_impossible_request_gives_no_results(agent):
    impossible = json.dumps({"hard": {"include_genres": ["Horror"], "max_runtime_min": 60,
                                      "max_age_rating": "G"}})
    agent.llm.responses = [impossible]
    result, trace = agent.recommend("G-rated horror under an hour", new_memory())
    assert result.status == "no_results"
    assert result.applied.max_age_rating == "G"              # never relaxed
    assert trace.totals.llm_calls == 1


def test_feedback_reruns_without_seen_movie(agent):
    memory = new_memory()
    agent.llm.responses = [EXTRACT, GOOD]
    agent.recommend("prompt", memory)
    again = json.dumps({"picks": [
        pick(7, "Edge of Tomorrow", "every battle feel fresh and exciting"),
        pick(4, "Top Gun: Maverick", "most thrilling I have seen in years"),
    ]})
    agent.llm.responses = [EXTRACT, again]
    from agent.memory import Feedback
    result, _ = agent.handle_feedback(Feedback(kind="seen", movie_id=8), memory)
    assert 8 in memory.seen_ids
    assert 8 not in {p.movie_id for p in result.picks}


def test_relax_ladder_never_touches_rating_or_exclusions():
    hard = HardConstraints(max_runtime_min=90, min_year=2020, include_genres=["Horror"],
                           exclude_genres=["Comedy"], max_age_rating="PG")
    history = []
    while (step := relax_once(hard, history)) is not None:
        hard, r = step
        history.append(r)
    assert [r.field for r in history] == ["max_runtime_min", "max_runtime_min", "min_year", "include_genres"]
    assert hard.max_age_rating == "PG" and hard.exclude_genres == ["Comedy"]
    assert next_action(1, None, 0) == "relax"
    assert next_action(10, None, 2) == "give_up"


def test_on_step_reports_each_step_live(agent):
    seen = []
    agent.llm.responses = [EXTRACT, GOOD]
    agent.recommend("prompt", new_memory(), on_step=lambda phase, ev: seen.append((phase, ev.step)))
    assert seen[:4] == [("start", "extract"), ("end", "extract"), ("start", "conflicts"), ("end", "conflicts")]
    assert ("end", "verify") in seen and seen[-1] == ("end", "final")


def test_broken_on_step_never_breaks_the_agent(agent):
    def boom(phase, ev):
        raise RuntimeError("display failed")
    agent.llm.responses = [EXTRACT, GOOD]
    result, _ = agent.recommend("prompt", new_memory(), on_step=boom)
    assert result.status == "ok"
