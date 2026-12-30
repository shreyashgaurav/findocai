import pytest

from findocai.evaluate import value_matches


@pytest.mark.parametrize(
    ("gold", "gold_unit", "value", "unit", "category", "expected"),
    [
        # q11: the deck's "$48.7B" is 48,700 vs gold 48,710; 0.02% off, passes.
        (48710, "usd_millions", 48700, "usd_millions", "chart", True),
        # 1% off is outside 0.5%.
        (96221, "usd_millions", 95260, "usd_millions", "table", False),
        # Right number, wrong unit: wrong answer.
        (96221, "usd_millions", 96221, "percent", "table", False),
        # Abstained (no value): wrong for an answerable question.
        (96221, "usd_millions", None, None, "table", False),
        # Percent edge: exactly 0.05 off passes, 0.1 off fails.
        (72.4, "percent", 72.45, "percent", "chart", True),
        (72.4, "percent", 72.5, "percent", "chart", False),
        # Multi-step percent gets ±0.2: 0.15 off passes here.
        (49.2, "percent", 49.35, "percent", "multi_step", True),
        # Per-share edge: half a cent passes, a cent fails.
        (4.87, "per_share", 4.875, "per_share", "table", True),
        (4.87, "per_share", 4.88, "per_share", "table", False),
    ],
)
def test_value_matches(gold, gold_unit, value, unit, category, expected):
    assert value_matches(gold, gold_unit, value, unit, category) is expected


def test_unknown_gold_unit_is_an_erro():
    with pytest.raises(ValueError):
        value_matches(1.0, "euros", 1.0, "euro", "table")
