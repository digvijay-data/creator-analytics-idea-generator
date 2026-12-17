"""Synthetic creator dataset generator.

Real per-post analytics from YouTube Studio or Instagram Insights are private, so
this module builds a realistic, fully documented stand-in. Every effect that is
baked into the data is listed in ``GROUND_TRUTH`` so the analysis can be checked
against what was planted (see ``tests/test_analysis.py``).

The data covers eight fictional Indian creators across six niches, posting
YouTube long-form videos, YouTube Shorts and Instagram Reels/Carousels between
January 2024 and December 2025.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Ground truth: the effects planted in the data (multipliers on expected views)
# --------------------------------------------------------------------------- #
GROUND_TRUTH = {
    "format": {"long_video": 1.00, "short": 1.55, "reel": 1.45, "carousel": 0.70},
    "prime_time_hours": (18, 21),  # 18:00-21:59 IST gets +30 %
    "prime_time_lift": 1.30,
    "weekend_lift": 1.10,
    "number_in_title_lift": 1.12,
    "question_title_lift": 1.05,
    "face_thumbnail_lift": 1.15,
    "hinglish_lift": 1.10,
    "ideal_title_length": (40, 65),
    "off_length_penalty": 0.90,
    "viral_rate": 0.02,
}


@dataclass(frozen=True)
class Creator:
    name: str
    niche: str
    base_views: float  # median views of an average long video at start of 2024
    monthly_growth: float  # audience growth per month
    posts_per_week: float
    platform_mix: dict  # format -> probability


CREATORS = [
    Creator("Masala Lab", "food", 42_000, 0.025, 4.0, {"long_video": 0.35, "short": 0.35, "reel": 0.20, "carousel": 0.10}),
    Creator("Tiffin Tales", "food", 9_000, 0.045, 5.0, {"long_video": 0.15, "short": 0.30, "reel": 0.40, "carousel": 0.15}),
    Creator("Byte Bazaar", "tech", 65_000, 0.020, 3.0, {"long_video": 0.55, "short": 0.30, "reel": 0.10, "carousel": 0.05}),
    Creator(
        "Paisa Pathshala", "finance", 30_000, 0.030, 3.5, {"long_video": 0.45, "short": 0.25, "reel": 0.15, "carousel": 0.15}
    ),
    Creator("FitDesi", "fitness", 18_000, 0.035, 5.0, {"long_video": 0.20, "short": 0.35, "reel": 0.35, "carousel": 0.10}),
    Creator("Exam Mantra", "education", 55_000, 0.015, 4.0, {"long_video": 0.60, "short": 0.25, "reel": 0.10, "carousel": 0.05}),
    Creator(
        "Ghumakkad Diaries", "travel", 25_000, 0.028, 2.0, {"long_video": 0.40, "short": 0.25, "reel": 0.30, "carousel": 0.05}
    ),
    Creator("Code Chai", "tech", 7_000, 0.060, 3.0, {"long_video": 0.40, "short": 0.40, "reel": 0.15, "carousel": 0.05}),
]

# Topic -> (multiplier, trend per year). Trend > 0 means the topic is rising.
TOPICS = {
    "food": {
        "street food": (1.45, 0.10),
        "budget recipes": (1.30, 0.15),
        "high protein meals": (1.20, 0.45),
        "restaurant review": (0.85, -0.10),
        "millet recipes": (1.05, 0.35),
        "festive sweets": (1.15, 0.00),
        "kitchen hacks": (1.10, 0.05),
        "regional thali": (1.00, 0.05),
    },
    "tech": {
        "AI tools": (1.35, 0.60),
        "phone review": (1.10, -0.05),
        "budget laptops": (1.15, 0.00),
        "coding tutorial": (0.95, 0.10),
        "tech news": (0.85, -0.10),
        "productivity apps": (1.05, 0.20),
        "gadget unboxing": (1.00, -0.15),
        "career in tech": (1.20, 0.25),
    },
    "finance": {
        "mutual funds": (1.20, 0.10),
        "income tax": (1.30, 0.05),
        "stock market basics": (1.10, 0.00),
        "credit cards": (1.05, 0.10),
        "personal budgeting": (1.00, 0.20),
        "crypto": (0.80, -0.20),
        "side hustles": (1.25, 0.35),
        "insurance": (0.85, 0.05),
    },
    "fitness": {
        "home workout": (1.20, 0.05),
        "fat loss": (1.30, 0.10),
        "yoga": (1.05, 0.10),
        "gym beginners": (1.10, 0.15),
        "desi diet plan": (1.25, 0.25),
        "supplements": (0.90, -0.05),
        "running": (0.95, 0.20),
        "transformation story": (1.35, 0.00),
    },
    "education": {
        "UPSC strategy": (1.25, 0.00),
        "study tips": (1.10, 0.10),
        "class 12 boards": (1.15, 0.00),
        "spoken English": (1.20, 0.15),
        "current affairs": (1.00, 0.05),
        "SSC exams": (0.95, -0.05),
        "AI for students": (1.30, 0.55),
        "career guidance": (1.05, 0.10),
    },
    "travel": {
        "budget trips": (1.35, 0.10),
        "hidden places": (1.25, 0.15),
        "hill stations": (1.10, 0.05),
        "travel vlog": (0.85, -0.10),
        "train journeys": (1.15, 0.20),
        "international on budget": (1.20, 0.25),
        "hotel review": (0.80, -0.05),
        "road trip": (1.00, 0.05),
    },
}

# Title templates. {t}=topic, {n}=number, {p}=price.
TEMPLATES_NUMBER = [
    "{n} {t} ideas you must try",
    "Top {n} {t} tips for beginners",
    "{n} {t} mistakes everyone makes",
    "I tried {n} {t} hacks under Rs {p}",
    "{n} best {t} picks for 2025",
]
TEMPLATES_QUESTION = [
    "Is {t} really worth it?",
    "Why is nobody talking about {t}?",
    "What happens when you try {t} for 30 days?",
    "Can you do {t} on a tight budget?",
]
TEMPLATES_PLAIN = [
    "{t} complete guide",
    "My honest take on {t}",
    "{t} explained simply in Hinglish",
    "The ultimate {t} vlog from start to finish with every single detail covered",
    "{t}",
    "A full day of {t}",
    "{t} - everything I learned after one year",
]

DURATION_SEC = {"long_video": (420, 1500), "short": (20, 59), "reel": (15, 90), "carousel": (0, 0)}
RETENTION = {"long_video": 0.38, "short": 0.72, "reel": 0.65, "carousel": np.nan}
SUBS_PER_1K = {"long_video": 4.0, "short": 1.2, "reel": 1.5, "carousel": 0.8}


def _title(rng: np.random.Generator, topic: str) -> str:
    roll = rng.random()
    if roll < 0.35:
        tpl = rng.choice(TEMPLATES_NUMBER)
    elif roll < 0.55:
        tpl = rng.choice(TEMPLATES_QUESTION)
    else:
        tpl = rng.choice(TEMPLATES_PLAIN)
    title = tpl.format(t=topic, n=int(rng.choice([3, 5, 7, 10, 12])), p=int(rng.choice([99, 199, 500, 1000])))
    return title[0].upper() + title[1:]


def generate(seed: int = 42, start: str = "2024-01-01", end: str = "2025-12-31") -> pd.DataFrame:
    """Return a DataFrame with one row per post."""
    rng = np.random.default_rng(seed)
    gt = GROUND_TRUTH
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    total_days = (end_ts - start_ts).days
    rows = []

    for creator in CREATORS:
        n_posts = int(creator.posts_per_week * total_days / 7)
        day_offsets = np.sort(rng.integers(0, total_days, n_posts))
        topics = list(TOPICS[creator.niche].items())
        formats = list(creator.platform_mix)
        fprobs = np.array(list(creator.platform_mix.values()))

        for day in day_offsets:
            # Creators mostly post in the evening, but not always.
            hour = int(rng.choice(np.arange(24), p=_hour_weights()))
            ts = start_ts + pd.Timedelta(days=int(day), hours=hour, minutes=int(rng.integers(0, 60)))
            months = day / 30.4
            fmt = rng.choice(formats, p=fprobs / fprobs.sum())
            topic, (t_mult, t_trend) = topics[rng.integers(len(topics))]
            title = _title(rng, topic)
            has_face = bool(rng.random() < 0.55) if fmt != "carousel" else False
            language = rng.choice(["English", "Hindi", "Hinglish"], p=[0.30, 0.25, 0.45])

            expected = creator.base_views * (1 + creator.monthly_growth) ** months
            expected *= gt["format"][fmt]
            expected *= t_mult * (1 + t_trend) ** (day / 365)
            if gt["prime_time_hours"][0] <= hour <= gt["prime_time_hours"][1]:
                expected *= gt["prime_time_lift"]
            if ts.dayofweek >= 5:
                expected *= gt["weekend_lift"]
            if any(ch.isdigit() for ch in title):
                expected *= gt["number_in_title_lift"]
            if title.endswith("?"):
                expected *= gt["question_title_lift"]
            if has_face:
                expected *= gt["face_thumbnail_lift"]
            if language == "Hinglish":
                expected *= gt["hinglish_lift"]
            lo, hi = gt["ideal_title_length"]
            if not lo <= len(title) <= hi:
                expected *= gt["off_length_penalty"]

            views = expected * rng.lognormal(0, 0.55)
            is_viral = rng.random() < gt["viral_rate"]
            if is_viral:
                views *= rng.uniform(5, 20)
            views = max(int(views), 50)

            like_rate = rng.normal({"long_video": 0.045, "short": 0.035, "reel": 0.055, "carousel": 0.07}[fmt], 0.008)
            likes = int(views * max(like_rate, 0.005))
            comments = int(views * max(rng.normal(0.004, 0.0015), 0.0002) * (1.6 if title.endswith("?") else 1))
            shares = int(views * max(rng.normal(0.006, 0.002), 0.0005) * (2.0 if creator.niche in ("food", "finance") else 1))
            saves = int(views * max(rng.normal(0.012 if fmt in ("carousel", "reel") else 0.004, 0.002), 0.0))
            dmin, dmax = DURATION_SEC[fmt]
            duration = int(rng.integers(dmin, dmax + 1)) if dmax else 0
            retention = RETENTION[fmt]
            avg_view_pct = float(np.clip(rng.normal(retention, 0.08), 0.05, 0.98)) if not np.isnan(retention) else np.nan
            subs = int(views / 1000 * SUBS_PER_1K[fmt] * rng.lognormal(0, 0.3))

            rows.append(
                {
                    "creator": creator.name,
                    "niche": creator.niche,
                    "platform": "Instagram" if fmt in ("reel", "carousel") else "YouTube",
                    "format": fmt,
                    "published_at": ts,
                    "title": title,
                    "topic": topic,
                    "language": language,
                    "thumbnail_has_face": has_face,
                    "duration_sec": duration,
                    "views": views,
                    "likes": likes,
                    "comments": comments,
                    "shares": shares,
                    "saves": saves,
                    "avg_view_pct": round(avg_view_pct, 3) if not np.isnan(avg_view_pct) else np.nan,
                    "followers_gained": subs,
                }
            )

    df = pd.DataFrame(rows).sort_values("published_at").reset_index(drop=True)
    df.insert(0, "post_id", [f"P{i:05d}" for i in range(1, len(df) + 1)])
    return df


def _hour_weights() -> np.ndarray:
    w = np.full(24, 0.6)
    w[0:7] = 0.1
    w[7:12] = 1.0
    w[12:18] = 1.4
    w[18:22] = 2.2
    w[22:24] = 0.8
    return w / w.sum()


if __name__ == "__main__":  # pragma: no cover
    out = generate()
    print(out.head())
    print(len(out), "posts")
