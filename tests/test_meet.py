import pytest

from powerlifting_predictor.meet import class_bodyweight, dots, weight_class


def test_weight_class_limits_are_inclusive():
    assert weight_class("M", 83.0) == "83" and weight_class("M", 83.1) == "93"
    assert weight_class("F", 40.0) == "47" and weight_class("F", 84.1) == "84+"


@pytest.mark.parametrize(
    ("sex", "name", "last", "expected"),
    [
        ("M", "83", 80.0, 80.0),
        ("M", "83", 87.4, 83.0),
        ("M", "83", 70.0, 74.1),
        ("M", "59", 55.0, 55.0),
        ("M", "120+", 150.0, 150.0),
        ("M", "120+", 110.0, 120.1),
        ("F", "63", None, 63.0),
        ("F", "84+", None, None),
    ],
)
def test_class_bodyweight_fits_the_class(sex, name, last, expected):
    assert class_bodyweight(sex, name, last) == expected


def test_dots_matches_openpowerlifting():
    # Swiss championship 2026, M 83 and F 63
    assert dots("M", 82.4, 792.5) == pytest.approx(537.20, abs=0.01)
    assert dots("F", 62.0, 465.0) == pytest.approx(505.04, abs=0.01)
