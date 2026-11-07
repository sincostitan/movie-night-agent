import pytest

from agent.ratings import max_rating_for_age, rating_allowed, rating_rank, stricter


def test_rank_order():
    assert rating_rank("G") < rating_rank("PG") < rating_rank("PG-13") < rating_rank("R")
    assert rating_rank("NR") is None
    assert rating_rank(None) is None


@pytest.mark.parametrize(
    "age,expected",
    [(5, "PG"), (9, "PG"), (10, "PG-13"), (12, "PG-13"), (16, "PG-13"), (17, None), (40, None)],
)
def test_age_mapping(age, expected):
    assert max_rating_for_age(age) == expected


def test_stricter():
    assert stricter("R", "PG-13") == "PG-13"
    assert stricter(None, "PG") == "PG"
    assert stricter(None, None) is None


def test_unrated_blocked_when_limit_set():
    assert rating_allowed(None, "PG-13") is False
    assert rating_allowed(None, None) is True
    assert rating_allowed("R", "PG-13") is False
    assert rating_allowed("PG", "PG-13") is True
