"""These run today: the schemas and the test-set file are already real."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from agent.schemas import AgentResult, ChooseOutput, ExtractedRequest, HardConstraints
from eval.dataset import EvalCase

TESTSET = Path(__file__).parents[1] / "eval" / "testset.jsonl"


def test_running_example_extraction_parses():
    raw = {
        "hard": {"exclude_genres": ["Fantasy"], "max_runtime_min": 130, "min_year": 2000},
        "soft": {"mood": ["exciting", "not boring"], "similar_to": ["Mission: Impossible", "John Wick"]},
        "audience": {"youngest_age": 12},
        "conflicts": [{
            "kind": "rating_vs_audience",
            "message": "John Wick is rated R but the youngest viewer is 12.",
            "resolution": "Keep the action style, limit results to PG-13.",
        }],
    }
    req = ExtractedRequest.model_validate(raw)
    assert req.hard.max_age_rating is None  # derived from age in code, not by the LLM


def test_unknown_genre_rejected():
    with pytest.raises(ValidationError):
        HardConstraints(exclude_genres=["Superhero"])


def test_choose_output_limits_picks():
    pick = {"movie_id": 1, "title": "x", "reason": "r", "quote": "q", "quote_chunk_id": "c"}
    ChooseOutput(picks=[pick, pick])
    with pytest.raises(ValidationError):
        ChooseOutput(picks=[pick] * 4)


def test_ok_result_needs_two_picks():
    with pytest.raises(ValidationError):
        AgentResult(status="ok", picks=[])
    AgentResult(status="no_results")


def test_testset_rows_valid_and_unique():
    rows = [json.loads(line) for line in TESTSET.read_text().splitlines() if line.strip()]
    cases = [EvalCase.model_validate(r) for r in rows]
    ids = [c.id for c in cases]
    assert len(ids) == len(set(ids))
