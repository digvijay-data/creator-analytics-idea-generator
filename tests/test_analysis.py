"""The synthetic data has known planted effects; the analysis must recover them."""

import numpy as np

from creator_analytics import analysis


def test_short_form_beats_long_and_carousel(df):
    fmt = analysis.format_performance(df).set_index("format")["median_index"]
    assert fmt["short"] > fmt["long_video"] > fmt["carousel"]
    assert fmt["reel"] > fmt["long_video"]


def test_long_video_converts_followers_best(df):
    fmt = analysis.format_performance(df).set_index("format")["followers_per_1k"]
    assert fmt.idxmax() == "long_video"


def test_planted_packaging_lifts_are_positive(df):
    lifts = analysis.title_feature_lift(df).set_index("feature")["lift"]
    for feature in ["Prime time (18-21h)", "Face in thumbnail", "Number in title", "Hinglish"]:
        assert lifts[feature] > 0.03, feature


def test_best_slot_is_evening(df):
    slots = analysis.best_posting_slots(df, top=3)
    assert any("18:00" in s for s in slots["slot"])


def test_rising_topic_detected(df):
    topics = analysis.topic_performance(df).set_index("topic")
    assert topics.loc["AI tools", "momentum"] > 0
    assert topics.loc["AI tools", "median_index"] > topics.loc["tech news", "median_index"]


def test_kpis_and_viral(df):
    k = analysis.kpi_summary(df)
    assert k["posts"] == len(df)
    assert 0 < k["viral_posts"] < 0.05 * len(df)


def test_leaderboard_and_heatmap(df):
    lb = analysis.creator_leaderboard(df)
    assert len(lb) == df["creator"].nunique()
    heat = analysis.posting_heatmap(df)
    assert list(heat.index)[:2] == ["Mon", "Tue"]
    assert heat.shape[1] == 8


def test_filter_creator(df):
    assert len(analysis.filter_creator(df, "All creators")) == len(df)
    assert set(analysis.filter_creator(df, "Masala Lab")["creator"]) == {"Masala Lab"}


def test_no_clear_lift_when_performance_is_random(df):
    """Shuffling performance removes every real effect, so almost nothing should be called clear."""
    clear = []
    for seed in range(6):
        shuffled = df.assign(performance_index=np.random.default_rng(seed).permutation(df["performance_index"]))
        clear += analysis.title_feature_lift(shuffled)["clear"].tolist()
    assert np.mean(clear) <= 0.12


def test_planted_effects_are_clear_with_enough_posts(df):
    lifts = analysis.title_feature_lift(df).set_index("feature")
    assert lifts.loc["Prime time (18-21h)", "clear"] and lifts.loc["Face in thumbnail", "clear"]
    assert (lifts["low"] <= lifts["lift"]).all() and (lifts["lift"] <= lifts["high"]).all()


def test_slot_estimate_does_not_repeat_a_lucky_cell(df):
    """One creator, few posts per cell: the highest past median overstates what comes next."""
    one = analysis.filter_creator(df, "Masala Lab")
    slots = analysis.best_posting_slots(one, top=1, min_posts=8)
    assert 1.0 <= slots.loc[0, "expected_index"] < 1.6


def test_slot_estimate_is_flat_when_timing_does_not_matter(df):
    shuffled = df.assign(performance_index=np.random.default_rng(1).permutation(df["performance_index"]))
    slots = analysis.best_posting_slots(shuffled, top=3)
    typical = shuffled["performance_index"].median()
    assert (slots["expected_index"] / typical < 1.1).all()


def test_best_slots_with_too_few_posts_is_empty(df):
    assert analysis.best_posting_slots(df.head(5)).empty


def test_dates_without_times_give_days_not_midnight(df):
    dates_only = df.assign(published_at=df["published_at"].dt.normalize(), hour=0, time_slot="Late night (0-6)")
    slots = analysis.best_posting_slots(dates_only)
    assert set(slots["slot"]) <= {"Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"}
    assert "Prime time (18-21h)" not in set(analysis.title_feature_lift(dates_only)["feature"])
