"""The synthetic data has known planted effects; the analysis must recover them."""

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
