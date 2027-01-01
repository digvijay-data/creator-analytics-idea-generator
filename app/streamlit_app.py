"""Streamlit dashboard: run with `streamlit run app/streamlit_app.py`."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from creator_analytics import analysis  # noqa: E402
from creator_analytics.data import REQUIRED_COLUMNS, DataValidationError, prepare  # noqa: E402
from creator_analytics.ideas import FORMAT_LABEL, generate_ideas, ideas_to_frame, llm_available  # noqa: E402
from creator_analytics.model import PerformanceModel  # noqa: E402
from creator_analytics.synthetic import generate  # noqa: E402

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#666666"
SAMPLE = ROOT / "data" / "creator_posts.csv"
REAL_SAMPLE = ROOT / "data" / "real_youtube_sample.csv"

st.set_page_config(page_title="Creator Analytics + Idea Generator", page_icon="📈", layout="wide")


@st.cache_data(show_spinner=False)
def load_sample() -> pd.DataFrame:
    raw = pd.read_csv(SAMPLE) if SAMPLE.exists() else generate()
    return prepare(raw)


@st.cache_data(show_spinner=False)
def load_upload(file_bytes: bytes) -> pd.DataFrame:
    from io import BytesIO

    return prepare(pd.read_csv(BytesIO(file_bytes)))


@st.cache_resource(show_spinner="Training the performance model...")
def train_model(_df: pd.DataFrame, key: str) -> PerformanceModel:
    model = PerformanceModel()
    model.fit(_df)
    return model


def style(fig, height=360):
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=40, b=10),
        plot_bgcolor="white",
        font=dict(color="#191919"),
        hoverlabel=dict(bgcolor="white"),
    )
    fig.update_xaxes(gridcolor="#eeeeee", zeroline=False)
    fig.update_yaxes(gridcolor="#eeeeee", zeroline=False)
    return fig


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
REAL = "Real YouTube channels (8)"
st.sidebar.title("📈 Creator Analytics")
source = st.sidebar.radio("Data", ["Sample dataset (8 creators)", REAL, "Upload my CSV"])
if source == "Upload my CSV":
    st.sidebar.caption(
        f"Required columns: {', '.join(REQUIRED_COLUMNS)}. Optional: creator, format, topic, "
        "likes, comments, shares, saves, followers_gained, language, thumbnail_has_face."
    )
    up = st.sidebar.file_uploader("CSV export", type="csv")
    if up is None:
        st.info("Upload a CSV to analyse your own channel, or switch back to the sample dataset.")
        st.stop()
    try:
        df = load_upload(up.getvalue())
    except DataValidationError as e:
        st.error(str(e))
        st.stop()
    data_key = f"upload-{hash(up.getvalue())}"
elif source == REAL:
    st.sidebar.caption(
        "Videos from 2006 to 2019, channel names left out. YouNiverse dataset (Ribeiro & West, 2021), CC BY 4.0. "
        "It has dates without times, and no thumbnails or follower counts."
    )
    df = load_upload(REAL_SAMPLE.read_bytes())
    data_key = "real"
else:
    df = load_sample()
    data_key = "sample"

creators = ["All creators"] + sorted(df["creator"].unique())
creator = st.sidebar.selectbox("Creator", creators, index=0)
min_d, max_d = df["published_at"].min().date(), df["published_at"].max().date()
date_range = st.sidebar.date_input("Date range", (min_d, max_d), min_value=min_d, max_value=max_d)
if isinstance(date_range, tuple) and len(date_range) == 2:
    df_view = df[(df["published_at"].dt.date >= date_range[0]) & (df["published_at"].dt.date <= date_range[1])]
else:
    df_view = df
view = analysis.filter_creator(df_view, creator)

st.sidebar.markdown("---")
st.sidebar.caption(
    "**Performance index** = a post's views ÷ the creator's median of their previous 30 posts. "
    "1.0 is a typical post; 2.0 means twice the usual reach."
)

st.title("Creator Analytics + Content Idea Generator")
st.caption(
    f"{creator} · {len(view):,} posts · {date_range[0] if isinstance(date_range, tuple) else min_d} to "
    f"{date_range[1] if isinstance(date_range, tuple) and len(date_range) == 2 else max_d}"
)

if view.empty:
    st.warning("No posts in this selection.")
    st.stop()

tab_overview, tab_content, tab_topics, tab_ideas, tab_model = st.tabs(
    ["Overview", "Formats & timing", "Topics", "💡 Idea generator", "Model"]
)

# --------------------------------------------------------------------------- #
# Overview
# --------------------------------------------------------------------------- #
with tab_overview:
    k = analysis.kpi_summary(view)
    c = st.columns(5)
    c[0].metric("Posts", f"{k['posts']:,}")
    c[1].metric("Total views", f"{k['total_views'] / 1e6:,.1f}M")
    c[2].metric(
        "Median views",
        f"{k['median_views']:,.0f}",
        f"{k['median_views_growth_qoq']:+.0%} last 90 days" if pd.notna(k["median_views_growth_qoq"]) else None,
    )
    c[3].metric("Avg engagement", f"{k['avg_engagement_rate']:.1%}")
    c[4].metric("Followers gained", f"{k['followers_gained']:,}")

    monthly = view.groupby("month").agg(views=("views", "sum"), posts=("post_id", "count")).reset_index()
    fig = px.area(
        monthly,
        x="month",
        y="views",
        title="Monthly views",
        color_discrete_sequence=[BLUE],
        labels={"month": "", "views": "Views"},
    )
    st.plotly_chart(style(fig), use_container_width=True)

    if creator == "All creators":
        st.subheader("Creator leaderboard")
        lb = analysis.creator_leaderboard(df_view)
        st.dataframe(
            lb,
            hide_index=True,
            use_container_width=True,
            column_config={
                "creator": "Creator",
                "niche": "Niche",
                "posts": "Posts",
                "total_views": st.column_config.NumberColumn("Total views", format="compact"),
                "median_views": st.column_config.NumberColumn("Median views", format="localized"),
                "followers_gained": st.column_config.NumberColumn("Followers gained", format="localized"),
                "engagement_rate": st.column_config.NumberColumn("Engagement", format="percent"),
                "views_growth": st.column_config.NumberColumn("Views growth", format="percent"),
            },
        )

    st.subheader("Top posts by performance index")
    viral = analysis.detect_viral(view)
    st.caption(f"{int(viral['is_viral'].sum())} posts flagged as viral outliers (log index above Q3 + 3×IQR).")
    st.dataframe(
        analysis.top_posts(view, 10),
        hide_index=True,
        use_container_width=True,
        column_config={
            "published_at": st.column_config.DatetimeColumn("Published", format="D MMM YYYY"),
            "creator": "Creator",
            "format": "Format",
            "title": "Title",
            "views": st.column_config.NumberColumn("Views", format="localized"),
            "performance_index": st.column_config.NumberColumn("Index", format="%.2fx"),
            "engagement_rate": st.column_config.NumberColumn("Engagement", format="percent"),
        },
    )

# --------------------------------------------------------------------------- #
# Formats & timing
# --------------------------------------------------------------------------- #
with tab_content:
    left, right = st.columns(2)
    fmt = analysis.format_performance(view)
    fmt["label"] = fmt["format"].map(lambda f: FORMAT_LABEL.get(f, f))
    with left:
        fig = px.bar(
            fmt,
            x="median_index",
            y="label",
            orientation="h",
            title="Reach by format (median index)",
            color_discrete_sequence=[BLUE],
            text=fmt["median_index"].map("{:.2f}x".format),
            hover_data={"posts": True, "label": False},
            labels={"median_index": "Median index", "label": ""},
        )
        fig.add_vline(x=1, line_dash="dash", line_color=GREY)
        st.plotly_chart(style(fig, 300), use_container_width=True)
    with right:
        fig = px.bar(
            fmt,
            x="followers_per_1k",
            y="label",
            orientation="h",
            title="Follower growth by format",
            color_discrete_sequence=[ORANGE],
            text=fmt["followers_per_1k"].map("{:.1f}".format),
            labels={"followers_per_1k": "Followers gained per 1,000 views", "label": ""},
        )
        if view["followers_gained"].any():
            st.plotly_chart(style(fig, 300), use_container_width=True)
        else:
            st.info("This data has no follower counts, so follower growth by format cannot be shown.")
    if source.startswith("Sample"):
        st.caption(
            "Shorts and Reels win on reach; long videos convert viewers into followers far better. "
            "Use short-form for discovery and long-form for growth."
        )

    timed = analysis.has_time_of_day(view)
    heat = analysis.posting_heatmap(view)
    fig = px.imshow(
        heat,
        color_continuous_scale="Blues",
        text_auto=".2f",
        aspect="auto",
        title="When to post: median index by day and time (IST)",
        labels={"color": "Index", "x": "", "y": ""},
    )
    if timed:
        st.plotly_chart(style(fig, 380), use_container_width=True)
    else:
        st.info("These posts have a date but no time of day, so only weekdays can be compared.")
    slots = analysis.best_posting_slots(view, min_posts=8 if creator != "All creators" else 15)
    if len(slots):
        st.success("Best slots: " if timed else "Best days: " + " · ".join(f"**{r.slot}** (expect {r.expected_index:.2f}x)" for r in slots.itertuples()))
        st.caption(
            "The best past result is partly luck. The expected value pools all posts from the same day and the same "
            "time of day and is pulled towards 1.0 when there is little evidence, so it holds up better for new posts."
        )

    lifts = analysis.title_feature_lift(view)
    if len(lifts):
        lifts["lift_pct"] = lifts["lift"] * 100
        fig = px.bar(
            lifts,
            x="lift_pct",
            y="feature",
            orientation="h",
            title="Packaging & timing lifts",
            text=lifts["lift_pct"].map("{:+.0f}%".format),
            error_x=(lifts["high"] - lifts["lift"]) * 100,
            error_x_minus=(lifts["lift"] - lifts["low"]) * 100,
            color=lifts["clear"].map({True: "Clear effect", False: "Could be chance"}),
            color_discrete_map={"Clear effect": BLUE, "Could be chance": "#c3c9d2"},
            category_orders={"feature": lifts["feature"].tolist()},
            labels={"lift_pct": "Change in median index (%)", "feature": "", "color": ""},
        )
        fig.update_traces(textposition="inside", insidetextanchor="start")
        st.plotly_chart(style(fig, 340), use_container_width=True)

# --------------------------------------------------------------------------- #
# Topics
# --------------------------------------------------------------------------- #
with tab_topics:
    base = view if creator == "All creators" else df_view[df_view["niche"] == view["niche"].mode().iat[0]]
    topics = analysis.topic_performance(base, min_posts=5)
    st.caption("Benchmarked against the whole niche" if creator != "All creators" else "All niches")
    fig = px.scatter(
        topics,
        x=topics["momentum"] * 100,
        y="median_index",
        size="posts",
        hover_name="topic",
        text="topic",
        color_discrete_sequence=[BLUE],
        title="Topic opportunity map (top-right = strong and rising)",
        labels={"x": "Momentum, last 6 months (%)", "median_index": "Median index"},
    )
    fig.update_traces(textposition="top center", textfont_size=10, marker=dict(line=dict(width=2, color="white")))
    fig.add_hline(y=1, line_dash="dash", line_color=GREY)
    fig.add_vline(x=0, line_dash="dash", line_color=GREY)
    st.plotly_chart(style(fig, 520), use_container_width=True)
    st.dataframe(
        topics,
        hide_index=True,
        use_container_width=True,
        column_config={
            "median_index": st.column_config.NumberColumn("Median index", format="%.2f"),
            "lift_vs_typical": st.column_config.NumberColumn("Lift", format="percent"),
            "momentum": st.column_config.NumberColumn("Momentum", format="percent"),
            "engagement_rate": st.column_config.NumberColumn("Engagement", format="percent"),
            "recent_share_of_posts": st.column_config.NumberColumn("Recent share", format="percent"),
        },
    )

# --------------------------------------------------------------------------- #
# Ideas
# --------------------------------------------------------------------------- #
with tab_ideas:
    model = train_model(df, data_key)
    target = creator if creator != "All creators" else st.selectbox("Generate ideas for", sorted(df["creator"].unique()))
    c1, c2, c3 = st.columns([1, 1, 2])
    n = c1.slider("Number of ideas", 3, 15, 8)
    has_llm = llm_available()
    use_llm = c2.toggle(
        "Use Claude (LLM)",
        value=has_llm,
        disabled=not has_llm,
        help="Set ANTHROPIC_API_KEY to enable. Without it the rules engine is used.",
    )
    c3.caption(
        "Ideas are built from the niche's strongest and rising topics, your best format and posting slot, "
        "then scored by the performance model."
    )
    if st.button("Generate ideas", type="primary"):
        with st.spinner("Thinking up ideas..."):
            ideas, engine = generate_ideas(df, target, model, n=n, use_llm=use_llm, seed=len(st.session_state))
        st.session_state["ideas"] = (ideas_to_frame(ideas), engine, target)

    if "ideas" in st.session_state:
        frame, engine, who = st.session_state["ideas"]
        st.caption(f"{len(frame)} ideas for **{who}** · engine: **{'Claude' if engine == 'llm' else 'rules'}**")
        for row in frame.itertuples():
            with st.container(border=True):
                a, b = st.columns([5, 1])
                a.markdown(f"**{row.title}**  \n{row.format_label} · post {row.suggested_slot} · topic: {row.topic}")
                a.caption(row.rationale)
                b.metric("Predicted", f"{row.predicted_index:.2f}x")
        st.download_button("Download ideas (CSV)", frame.to_csv(index=False), "content_ideas.csv", "text/csv")

# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
with tab_model:
    model = train_model(df, data_key)
    rep = model.report
    c = st.columns(4)
    c[0].metric("R² (log index)", f"{rep.r2:.3f}", f"baseline {rep.baseline_r2:.3f}", delta_color="off")
    c[1].metric("MAE (index)", f"{rep.mae_index:.3f}", f"baseline {rep.baseline_mae_index:.3f}", delta_color="off")
    c[2].metric("Top-rated fifth of posts", f"{rep.top_fifth_index:.2f}x", f"others {rep.other_index:.2f}x", delta_color="off")
    c[3].metric("Train / test posts", f"{rep.n_train:,} / {rep.n_test:,}")
    st.caption(
        f"Time-based split: the model is tested on posts published from {rep.test_start} onward, "
        "so it is always predicting the future, never the past."
    )
    imp = rep.importance.head(10)
    fig = px.bar(
        imp,
        x="importance",
        y="feature",
        orientation="h",
        color_discrete_sequence=[BLUE],
        title="Permutation importance",
        labels={"importance": "Drop in R²", "feature": ""},
    )
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(style(fig, 380), use_container_width=True)

    st.subheader("Score a draft post")
    d1, d2, d3 = st.columns(3)
    title = d1.text_input("Title", "7 high protein breakfast ideas under Rs 100")
    fmt_choice = d2.selectbox("Format", list(FORMAT_LABEL), format_func=FORMAT_LABEL.get)
    niches = sorted(df["niche"].unique())
    niche = d3.selectbox("Niche", niches, index=niches.index("food") if "food" in niches else 0)
    e1, e2, e3, e4 = st.columns(4)
    topic_options = sorted(df.loc[df["niche"] == niche, "topic"].unique())
    topic = e1.selectbox(
        "Topic", topic_options, index=topic_options.index("high protein meals") if "high protein meals" in topic_options else 0
    )
    day = e2.selectbox("Day", ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], index=5)
    hour = e3.slider("Hour (IST)", 0, 23, 19)
    face = e4.checkbox("Face in thumbnail", True)
    from creator_analytics.ideas import _draft_frame  # local helper reuse

    draft = _draft_frame(
        [
            {
                "title": title or "Untitled",
                "topic": topic,
                "format": fmt_choice,
                "day_of_week": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"].index(day),
                "hour": hour,
                "thumbnail_has_face": face,
            }
        ],
        niche,
        creator,
    )
    score = float(model.predict_index(draft)[0])
    st.metric("Expected performance", f"{score:.2f}x a typical post")
    if creator == "All creators":
        st.caption("Pick a creator in the sidebar to also compare the title with that creator's past posts.")
