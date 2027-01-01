import numpy as np
import pandas as pd

from creator_analytics import history
from creator_analytics.data import prepare
from creator_analytics.ideas import build_context, generate_ideas
from creator_analytics.model import PerformanceModel


def _posts(titles, index, creator="A"):
    return pd.DataFrame({"creator": creator, "title": titles, "performance_index": index,
                         "published_at": pd.date_range("2025-01-01", periods=len(titles), freq="D")})


def test_a_post_never_sees_itself_or_the_future():
    past, _ = history.build(_posts(["budget phone", "budget phone", "budget phone"], [8.0, 8.0, 0.1]))
    assert past["similar_titles"].iloc[0] == 0
    assert past["similar_titles"].iloc[2] > past["similar_titles"].iloc[1] > 0
    changed, _ = history.build(_posts(["budget phone", "budget phone", "budget phone"], [8.0, 8.0, 50.0]))
    pd.testing.assert_frame_equal(past, changed)


def test_row_order_does_not_matter():
    posts = _posts(["a hit song", "song again", "other thing"], [3.0, 2.0, 1.0])
    expected, _ = history.build(posts)
    shuffled, _ = history.build(posts.iloc[[2, 0, 1]])
    pd.testing.assert_frame_equal(expected, shuffled.sort_index())


def test_creators_do_not_share_history():
    both = pd.concat([_posts(["budget phone"] * 3, [9.0] * 3, "A"), _posts(["budget phone"] * 3, [0.2] * 3, "B")],
                     ignore_index=True)
    _, histories = history.build(both)
    drafts = pd.DataFrame({"creator": ["A", "B", "new"], "title": ["budget phone"] * 3})
    a, b, new = history.for_drafts(drafts, histories)["similar_titles"]
    assert a > 0 > b and new == 0


def test_hindi_words_stay_whole():
    assert history.words("आसान रेसिपी 2026") == {"आसान", "रेसिपी", "2026"}


def test_works_on_real_channels_with_dates_only():
    raw = pd.read_csv("data/real_youtube_sample.csv")
    df = prepare(raw)
    model = PerformanceModel()
    report = model.fit(df)
    assert report.spearman > 0.2 and report.top_fifth_index > report.other_index
    creator = df["creator"].iloc[0]
    ideas, _ = generate_ideas(df, creator, model, n=3, use_llm=False)
    assert len(ideas) == 3 and ":" not in build_context(df, creator)["best_slot"]
    assert np.isfinite([i.predicted_index for i in ideas]).all()
