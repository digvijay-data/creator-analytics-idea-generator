"""Descriptive analytics: what works, when, and for whom.

All comparisons use the median *performance index* (views relative to the
creator's own recent typical post) so results are not dominated by the biggest
channel or by a few viral outliers.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import DAY_NAMES


def filter_creator(df: pd.DataFrame, creator: str | None) -> pd.DataFrame:
    return df if creator in (None, "All creators") else df[df["creator"] == creator]


def kpi_summary(df: pd.DataFrame) -> dict:
    """Headline numbers for a slice of posts."""
    if df.empty:
        return {"posts": 0}
    last_90 = df["published_at"].max() - pd.Timedelta(days=90)
    recent, prior = (
        df[df["published_at"] > last_90],
        df[(df["published_at"] <= last_90) & (df["published_at"] > last_90 - pd.Timedelta(days=90))],
    )
    growth = (recent["views"].median() / prior["views"].median() - 1) if len(prior) and len(recent) else np.nan
    return {
        "posts": int(len(df)),
        "total_views": int(df["views"].sum()),
        "median_views": float(df["views"].median()),
        "avg_engagement_rate": float(df["engagement_rate"].mean()),
        "followers_gained": int(df["followers_gained"].sum()),
        "median_views_growth_qoq": float(growth),
        "viral_posts": int(detect_viral(df)["is_viral"].sum()),
    }


def creator_leaderboard(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["creator", "niche"])
    out = g.agg(
        posts=("post_id", "count"),
        total_views=("views", "sum"),
        median_views=("views", "median"),
        engagement_rate=("engagement_rate", "mean"),
        followers_gained=("followers_gained", "sum"),
    ).reset_index()
    # Audience growth: median views in the last 6 months vs the first 6 months.
    first = df[df["published_at"] < df["published_at"].min() + pd.Timedelta(days=182)].groupby("creator")["views"].median()
    last = df[df["published_at"] > df["published_at"].max() - pd.Timedelta(days=182)].groupby("creator")["views"].median()
    out["views_growth"] = out["creator"].map(last / first - 1)
    return out.sort_values("total_views", ascending=False).reset_index(drop=True)


def _lift_table(df: pd.DataFrame, by: str, min_posts: int = 10) -> pd.DataFrame:
    overall = df["performance_index"].median()
    t = (
        df.groupby(by, observed=True)
        .agg(
            posts=("post_id", "count"),
            median_index=("performance_index", "median"),
            median_views=("views", "median"),
            engagement_rate=("engagement_rate", "mean"),
            followers_per_1k=("followers_per_1k_views", "mean"),
        )
        .reset_index()
    )
    t = t[t["posts"] >= min_posts]
    t["lift_vs_typical"] = t["median_index"] / overall - 1
    return t.sort_values("median_index", ascending=False).reset_index(drop=True)


def format_performance(df: pd.DataFrame) -> pd.DataFrame:
    return _lift_table(df, "format")


def time_slot_performance(df: pd.DataFrame) -> pd.DataFrame:
    return _lift_table(df, "time_slot")


def posting_heatmap(df: pd.DataFrame, min_posts: int = 5) -> pd.DataFrame:
    """Median performance index by day of week x 3-hour block (cells with < min_posts are left blank)."""
    d = df.assign(hour_block=(df["hour"] // 3) * 3)
    pivot = d.pivot_table(index="day_name", columns="hour_block", values="performance_index", aggfunc="median")
    counts = d.pivot_table(index="day_name", columns="hour_block", values="performance_index", aggfunc="count")
    pivot = pivot.where(counts >= min_posts)
    pivot = pivot.reindex([n for n in DAY_NAMES if n in pivot.index])
    pivot.columns = [f"{h:02d}-{h + 2:02d}h" for h in pivot.columns]
    return pivot


def has_time_of_day(df: pd.DataFrame) -> bool:
    """YouTube Studio exports only dates, which pandas reads as midnight. That is not a posting time."""
    return bool((df["published_at"] != df["published_at"].dt.normalize()).any())


def _shrunk_effects(values: pd.Series, groups: pd.Series) -> pd.Series:
    """Average effect of each group, pulled towards zero when it rests on few or noisy posts.

    Empirical Bayes: the spread between groups that chance alone would give is subtracted first,
    and what is left decides how far each group's own average is trusted.
    """
    g = values.groupby(groups)
    n, mean = g.size(), g.mean()
    noise = ((values - groups.map(mean)) ** 2).sum() / max(len(values) - len(n), 1)
    centre = np.average(mean, weights=n)
    between = np.average((mean - centre) ** 2, weights=n) - noise * (len(n) - 1) / n.sum()
    if between <= 0:
        return mean * 0.0
    return (mean - centre) * between / (between + noise / n)


def best_posting_slots(df: pd.DataFrame, top: int = 3, min_posts: int = 15) -> pd.DataFrame:
    """Best day and 3-hour block, with an estimate that is meant to hold for the *next* posts.

    The raw median of the best cell is not that: with 56 cells and a few posts in each, the
    highest one is mostly luck. So the estimate adds a day effect and a time-of-day effect, each
    learned from all posts sharing it and shrunk towards "no difference".
    ``median_index`` is the raw past median, ``expected_index`` the estimate used for ranking.
    """
    d = df[df["performance_index"] > 0].assign(hour_block=lambda x: (x["hour"] // 3) * 3)
    if d.empty:
        return pd.DataFrame(columns=["slot", "posts", "median_index", "expected_index"])
    log_index = np.log(d["performance_index"])
    lo, hi = log_index.quantile([0.02, 0.98])   # one viral post should not decide the slot
    log_index = log_index.clip(lo, hi)
    day, block = _shrunk_effects(log_index, d["day_name"]), _shrunk_effects(log_index, d["hour_block"])
    g = (
        d.groupby(["day_name", "hour_block"])
        .agg(posts=("post_id", "count"), median_index=("performance_index", "median"))
        .reset_index()
    )
    centre = np.log(d["performance_index"].median())
    g["expected_index"] = np.exp(centre + g["day_name"].map(day) + g["hour_block"].map(block))
    g = g[g["posts"] >= min_posts].sort_values(["expected_index", "posts"], ascending=False).head(top)
    if g.empty:
        return pd.DataFrame(columns=["slot", "posts", "median_index", "expected_index"])
    g["slot"] = g["day_name"]
    if has_time_of_day(d):
        g["slot"] += " " + g["hour_block"].map(lambda h: f"{h:02d}:00-{h + 3:02d}:00")
    return g[["slot", "posts", "median_index", "expected_index"]].reset_index(drop=True)


def _lift_range(with_f: np.ndarray, without_f: np.ndarray, draws: int = 300, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap range of median(with) / median(without) - 1."""
    rng = np.random.default_rng(seed)
    a = np.median(rng.choice(with_f, (draws, len(with_f))), axis=1)
    b = np.median(rng.choice(without_f, (draws, len(without_f))), axis=1)
    low, high = np.quantile(a / b - 1, [0.025, 0.975])
    return float(low), float(high)


def title_feature_lift(df: pd.DataFrame) -> pd.DataFrame:
    """Lift of the median performance index when a feature is present, with a 95% range."""
    rows = []
    checks = {
        "Number in title": df["title_has_number"],
        "Question title": df["title_is_question"],
        "Face in thumbnail": df["thumbnail_has_face"],
        "Title 40-65 chars": df["title_length_bucket"] == "Ideal (40-65)",
        "Hinglish": df["language"] == "Hinglish",
        "Weekend post": df["is_weekend"],
        "Prime time (18-21h)": df["time_slot"] == "Prime time (18-21)",
    }
    if not has_time_of_day(df):
        del checks["Prime time (18-21h)"]
    for name, mask in checks.items():
        mask = mask.fillna(False).astype(bool)
        if mask.sum() < 10 or (~mask).sum() < 10:
            continue
        index = df["performance_index"].dropna()
        present = mask[index.index]
        inside, outside = index[present], index[~present]
        with_f, without_f = inside.median(), outside.median()
        low, high = _lift_range(inside.to_numpy(), outside.to_numpy())
        rows.append(
            {
                "feature": name,
                "posts_with": int(mask.sum()),
                "median_with": with_f,
                "median_without": without_f,
                "lift": with_f / without_f - 1,
                "low": low,
                "high": high,
                "clear": low > 0 or high < 0,   # the whole range is on one side of zero
            }
        )
    return pd.DataFrame(rows).sort_values("lift", ascending=False).reset_index(drop=True)


def topic_performance(df: pd.DataFrame, recent_days: int = 180, min_posts: int = 8) -> pd.DataFrame:
    """Topic leaderboard with momentum (recent median index vs earlier)."""
    t = _lift_table(df, ["niche", "topic"], min_posts=min_posts)
    cutoff = df["published_at"].max() - pd.Timedelta(days=recent_days)
    recent = df[df["published_at"] > cutoff].groupby("topic")["performance_index"].median()
    before = df[df["published_at"] <= cutoff].groupby("topic")["performance_index"].median()
    share_recent = df[df["published_at"] > cutoff]["topic"].value_counts(normalize=True)
    t["momentum"] = t["topic"].map(recent / before - 1).fillna(0.0)
    t["recent_share_of_posts"] = t["topic"].map(share_recent).fillna(0.0)
    return t


def monthly_trend(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby(["month", "creator"])
        .agg(
            views=("views", "sum"),
            posts=("post_id", "count"),
            median_views=("views", "median"),
            engagement_rate=("engagement_rate", "mean"),
        )
        .reset_index()
    )


def detect_viral(df: pd.DataFrame, k: float = 3.0) -> pd.DataFrame:
    """Flag posts whose log performance index is an upper outlier (Tukey fence, k*IQR)."""
    out = df.copy()
    log_idx = np.log(out["performance_index"].clip(lower=1e-6))
    q1, q3 = log_idx.quantile([0.25, 0.75])
    out["is_viral"] = log_idx > q3 + k * (q3 - q1)
    return out


def top_posts(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    cols = ["published_at", "creator", "format", "title", "views", "performance_index", "engagement_rate"]
    return df.sort_values("performance_index", ascending=False)[cols].head(n).reset_index(drop=True)
