import numpy as np
import pandas as pd
import pytest

from creator_analytics.data import DataValidationError, guess_topic, prepare
from creator_analytics.synthetic import CREATORS, generate


def test_synthetic_is_deterministic():
    a, b = generate(seed=1), generate(seed=1)
    pd.testing.assert_frame_equal(a, b)


def test_synthetic_shape_and_sanity(raw):
    assert raw["creator"].nunique() == len(CREATORS)
    assert len(raw) > 2500
    assert (raw["views"] > 0).all()
    assert (raw["likes"] <= raw["views"]).all()
    assert raw["post_id"].is_unique


def test_prepare_adds_features(df):
    for col in ["engagement_rate", "performance_index", "time_slot", "title_has_number", "is_weekend"]:
        assert col in df.columns
    assert df["performance_index"].notna().all()
    # The index is relative to each creator, so the typical post sits near 1.0.
    medians = df.groupby("creator")["performance_index"].median()
    assert medians.between(0.8, 1.3).all()


def test_prepare_minimal_upload_with_aliases():
    raw = pd.DataFrame(
        {
            "Video title": ["5 budget recipes for hostel students", "Is crypto dead?", "Street food tour"] * 10,
            "Video publish time": pd.date_range("2025-01-01", periods=30, freq="D").astype(str),
            "Views": np.arange(1000, 31000, 1000),
        }
    )
    out = prepare(raw)
    assert len(out) == 30
    assert set(out["creator"]) == {"My Channel"}
    assert out["title_is_question"].sum() == 10
    assert out["topic"].notna().all()


def test_prepare_rejects_missing_columns():
    with pytest.raises(DataValidationError, match="views"):
        prepare(pd.DataFrame({"title": ["a"], "published_at": ["2025-01-01"]}))


def test_prepare_drops_bad_rows():
    raw = pd.DataFrame(
        {"title": ["a", "b", "c"], "published_at": ["2025-01-01", "not a date", "2025-01-03"], "views": [100, 200, -5]}
    )
    assert len(prepare(raw)) == 1


def test_guess_topic():
    assert guess_topic("10 Budget Recipes for students") == "budget recipes"
    assert guess_topic("???") == "other"
