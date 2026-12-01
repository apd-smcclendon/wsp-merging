from wma.scoring import extract_gold, extract_pred


def test_extract_gold():
    assert extract_gold(" Janet has 3 eggs.\n#### 1,234") == 1234.0
    assert extract_gold("no marker") is None


def test_extract_pred_prefers_marker_then_last_number():
    assert extract_pred("so the total is 18\n#### 18") == 18.0
    assert extract_pred("she makes 9 and then 4 more, 13.") == 13.0
    assert extract_pred("no numbers here") is None
    assert extract_pred("12 apples\nQuestion: next one has 99") == 12.0  # stops at the next question
    assert extract_pred("costs $1,500.50 total") == 1500.5
