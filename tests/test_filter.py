from agent.filter import hard_filter, violations
from agent.schemas import HardConstraints

# The running example after conflict resolution: not fantasy, ~2h, 2000+, PG-13.
EXAMPLE = HardConstraints(
    exclude_genres=["Fantasy"], max_runtime_min=130, min_year=2000, max_age_rating="PG-13"
)


def test_example_request(movies):
    kept = hard_filter(movies, EXAMPLE)
    # MI Fallout too long, John Wick R, Harry Potter fantasy, Speed 1994+R,
    # unrated film blocked; Top Gun 131 > 130 also fails.
    assert set(kept.movie_id) == set()


def test_runtime_boundary_is_inclusive(movies):
    kept = hard_filter(movies, EXAMPLE.model_copy(update={"max_runtime_min": 131}))
    assert set(kept.movie_id) == {4}


def test_exclude_ids(movies):
    kept = hard_filter(movies, HardConstraints(), exclude_ids=[1, 2])
    assert 1 not in set(kept.movie_id) and 2 not in set(kept.movie_id)


def test_include_genres_is_any_of(movies):
    kept = hard_filter(movies, HardConstraints(include_genres=["Drama", "Fantasy"]))
    assert set(kept.movie_id) == {3, 4}


def test_violations_explain_each_rule(movies):
    john_wick = movies.set_index("movie_id").loc[2].to_dict()
    v = violations(john_wick, EXAMPLE)
    assert len(v) == 1 and "R" in v[0]


def test_filter_agrees_with_violations(movies):
    kept = set(hard_filter(movies, EXAMPLE.model_copy(update={"max_runtime_min": 150})).movie_id)
    by_rule = {r.movie_id for r in movies.itertuples() if not violations(r._asdict(), EXAMPLE.model_copy(update={"max_runtime_min": 150}))}
    assert kept == by_rule
