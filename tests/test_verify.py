from agent.verify import normalise, quote_in_text

REVIEW = "The flight sequences are the most thrilling I have seen in years."


def test_exact_quote_found():
    assert quote_in_text("most thrilling I have seen in years", REVIEW)


def test_whitespace_case_and_curly_quotes_ignored():
    assert quote_in_text("The  FLIGHT sequences   are the most", REVIEW)
    assert normalise("“Great” — fun") == normalise('"great" - fun')


def test_paraphrase_rejected():
    assert not quote_in_text("the flying scenes are the most exciting in years", REVIEW)


def test_leading_trailing_ellipsis_allowed():
    assert quote_in_text("...the most thrilling I have seen...", REVIEW)


