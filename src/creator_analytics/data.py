"""Loading, validating and feature-engineering post-level creator data.

Works with the bundled synthetic dataset and with your own export, as long as it
has the required columns below. Optional columns are filled with sensible
defaults so every downstream function keeps working.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ["published_at", "title", "views"]
OPTIONAL_DEFAULTS = {
    "post_id": None,
    "creator": "My Channel",
    "niche": "general",
    "platform": "unknown",
    "format": "unknown",
    "topic": None,
    "language": "unknown",
    "thumbnail_has_face": False,
    "duration_sec": 0,
    "likes": 0,
    "comments": 0,
    "shares": 0,
    "saves": 0,
    "avg_view_pct": np.nan,
    "followers_gained": 0,
}

# Common aliases from YouTube Studio / Instagram exports -> our names.
ALIASES = {
    "video title": "title",
    "caption": "title",
    "video publish time": "published_at",
    "publish time": "published_at",
    "date": "published_at",
    "impressions views": "views",
    "plays": "views",
    "reach": "views",
    "subscribers": "followers_gained",
    "subscribers gained": "followers_gained",
    "follows": "followers_gained",
    "average percentage viewed (%)": "avg_view_pct",
}

DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
STOPWORDS = set(
    "a an the and or of for to in on with you your my i is are be it this that how why what when "
    "can every everyone nobody must try tips ideas best top beginners really worth honest take "
    "complete guide explained simply hinglish ultimate vlog start finish single detail covered full "
    "day learned after one year happens days tight under rs mistakes makes picks hacks "
    "talking about do".split()
)


class DataValidationError(ValueError):
    """Raised when an input file cannot be used."""


def load_csv(path: str | Path) -> pd.DataFrame:
    return prepare(pd.read_csv(path))


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    """Normalise column names, validate, fill defaults and add derived features."""
    df = raw.copy()
    df.columns = [ALIASES.get(c.strip().lower(), c.strip().lower().replace(" ", "_")) for c in df.columns]

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataValidationError(f"Missing required column(s): {', '.join(missing)}")

    df["published_at"] = pd.to_datetime(df["published_at"], errors="coerce")
    df["views"] = pd.to_numeric(df["views"], errors="coerce")
    bad = df["published_at"].isna() | df["views"].isna() | (df["views"] < 0)
    if bad.all():
        raise DataValidationError("No usable rows: check the published_at and views columns.")
    df = df.loc[~bad].copy()

    for col, default in OPTIONAL_DEFAULTS.items():
        if col not in df.columns:
            df[col] = default
    if df["post_id"].isna().all():
        df["post_id"] = [f"P{i:05d}" for i in range(1, len(df) + 1)]
    if df["topic"].isna().all():
        df["topic"] = df["title"].map(guess_topic)
    df["topic"] = df["topic"].fillna("other")

    for col in ["likes", "comments", "shares", "saves", "followers_gained", "duration_sec"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    df["thumbnail_has_face"] = df["thumbnail_has_face"].astype(str).str.lower().isin(["true", "1", "yes"])
    df["title"] = df["title"].astype(str)

    return add_features(df.sort_values("published_at").reset_index(drop=True))


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    ts = df["published_at"]
    df["date"] = ts.dt.date
    df["month"] = ts.dt.to_period("M").dt.to_timestamp()
    df["hour"] = ts.dt.hour
    df["day_of_week"] = ts.dt.dayofweek
    df["day_name"] = df["day_of_week"].map(dict(enumerate(DAY_NAMES)))
    df["is_weekend"] = df["day_of_week"] >= 5
    df["time_slot"] = pd.cut(
        df["hour"],
        bins=[-1, 6, 11, 17, 21, 23],
        labels=["Late night (0-6)", "Morning (7-11)", "Afternoon (12-17)", "Prime time (18-21)", "Night (22-23)"],
    ).astype(str)

    interactions = df[["likes", "comments", "shares", "saves"]].sum(axis=1)
    df["engagement_rate"] = np.where(df["views"] > 0, interactions / df["views"], 0.0)
    df["followers_per_1k_views"] = np.where(df["views"] > 0, df["followers_gained"] / df["views"] * 1000, 0.0)

    title = df["title"]
    df["title_length"] = title.str.len()
    df["title_has_number"] = title.str.contains(r"\d", regex=True)
    df["title_is_question"] = title.str.strip().str.endswith("?")
    df["title_length_bucket"] = pd.cut(
        df["title_length"], bins=[0, 39, 65, 1000], labels=["Short (<40)", "Ideal (40-65)", "Long (>65)"]
    ).astype(str)

    # Performance index: views relative to the creator's rolling median of the
    # previous 30 posts. This removes audience-size and growth effects so a small
    # and a large creator can be compared on the same scale (1.0 = typical post).
    df["performance_index"] = df.groupby("creator", group_keys=False)["views"].apply(_relative_to_rolling_median)
    return df


def _relative_to_rolling_median(views: pd.Series, window: int = 30) -> pd.Series:
    baseline = views.rolling(window, min_periods=5).median().shift(1)
    baseline = baseline.fillna(views.expanding().median())
    return views / baseline.replace(0, np.nan)


def guess_topic(title: str) -> str:
    """Crude topic fallback for uploads without a topic column: first two keywords."""
    words = [w for w in re.findall(r"[A-Za-z]+", str(title).lower()) if w not in STOPWORDS and len(w) > 2]
    return " ".join(words[:2]) if words else "other"
