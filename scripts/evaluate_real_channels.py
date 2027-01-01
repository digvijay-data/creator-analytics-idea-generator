"""Test the analysis on real YouTube channels instead of generated ones.

Data: YouNiverse (Ribeiro & West, ICWSM 2021), CC BY 4.0, https://zenodo.org/record/4650046.
The first 120 MB of the metadata file is enough (about 650,000 videos):

  curl -L -r 0-120000000 -o youniverse_slice.gz \\
    "https://zenodo.org/api/records/4650046/files/yt_metadata_en.jsonl.gz/content"
  python scripts/evaluate_real_channels.py youniverse_slice.gz

Dates in this data have no time of day, so posting hours cannot be tested, only weekdays.
"""

import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from creator_analytics import analysis  # noqa: E402
from creator_analytics.data import prepare  # noqa: E402
from creator_analytics.model import PerformanceModel  # noqa: E402

CATEGORIES = {"Education", "Howto & Style", "Science & Technology", "People & Blogs", "Travel & Events",
              "Entertainment", "Comedy", "Gaming", "Sports", "Autos & Vehicles", "Pets & Animals", "Film & Animation"}
CHANNELS, MIN_VIDEOS, MAX_VIDEOS, MIN_AGE_DAYS = 300, 100, 300, 30
SAMPLE_CHANNELS = (1, 2, 3, 4, 5, 7, 9, 10)   # for the dashboard: varied subjects, no explicit titles


def read_slice(path: Path):
    """Rows of a cut-off gzip file, up to the last complete line."""
    unzip, rest = zlib.decompressobj(31), b""
    with open(path, "rb") as f:
        while block := f.read(1 << 22):
            *lines, rest = (rest + unzip.decompress(block)).split(b"\n")
            for line in lines:
                yield json.loads(line)


def load(path: Path, seed: int = 7) -> pd.DataFrame:
    rows = [(v["channel_id"], v["categories"], v["upload_date"], v["crawl_date"], v["title"], v["duration"],
             v["view_count"], v["like_count"]) for v in read_slice(path) if v["categories"] in CATEGORIES]
    df = pd.DataFrame(rows, columns=["creator", "niche", "published_at", "seen", "title", "duration_sec", "views", "likes"])
    df["published_at"], df["seen"] = pd.to_datetime(df["published_at"]), pd.to_datetime(df["seen"].str[:10])
    df = df[(df["seen"] - df["published_at"]).dt.days >= MIN_AGE_DAYS].dropna(subset=["views", "title"])   # views had time to settle
    counts = df["creator"].value_counts()
    eligible = sorted(counts[counts >= MIN_VIDEOS].index)
    chosen = np.random.default_rng(seed).permutation(eligible)[:CHANNELS]
    df = df[df["creator"].isin(chosen)].sort_values("published_at").groupby("creator").tail(MAX_VIDEOS)
    df["niche"] = df.groupby("creator")["niche"].transform(lambda s: s.mode().iat[0])
    names = {c: f"Channel {i:03d}" for i, c in enumerate(chosen, 1)}
    df["creator"] = df["creator"].map(names)
    return df.drop(columns="seen").assign(platform="YouTube", format="long_video", language="English")


def best_day_check(df: pd.DataFrame) -> dict:
    """Pick each channel's best weekday from its first 70% of videos, look at its last 30%."""
    promised, later = {"raw": [], "estimate": []}, {"raw": [], "estimate": []}
    for _, posts in df.groupby("creator"):
        cut = int(len(posts) * 0.7)
        past, future = posts.iloc[:cut], posts.iloc[cut:]
        days = past.groupby("day_name")["performance_index"].agg(["size", "median"]).query("size >= 8")
        estimate = analysis.best_posting_slots(past, top=1, min_posts=8)
        if days.empty or estimate.empty:
            continue
        picks = {"raw": (days["median"].idxmax(), days["median"].max()),
                 "estimate": (estimate.loc[0, "slot"].split(" ")[0], estimate.loc[0, "expected_index"])}
        usual = future["performance_index"].median()
        for name, (day, value) in picks.items():
            result = future.loc[future["day_name"] == day, "performance_index"]
            if len(result):
                # both relative to the channel's own typical post in the same period
                promised[name].append(value / past["performance_index"].median())
                later[name].append(result.median() / usual)
    return {name: {"channels": len(promised[name]), "promised": round(float(np.median(promised[name])), 3),
                   "later": round(float(np.median(later[name])), 3)} for name in promised}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("slice", type=Path)
    parser.add_argument("--sample", type=Path, help="also save a few channels for the dashboard")
    args = parser.parse_args()
    raw = load(args.slice)
    if args.sample:
        names = [f"Channel {i:03d}" for i in SAMPLE_CHANNELS]
        raw[raw["creator"].isin(names)].drop(columns=["platform", "language"]).to_csv(args.sample, index=False)
    df = prepare(raw)
    report = PerformanceModel().fit(df)
    lifts = analysis.title_feature_lift(df)
    out = {
        "channels": int(df["creator"].nunique()), "videos": len(df),
        "from": str(df["published_at"].min().date()), "to": str(df["published_at"].max().date()),
        "lifts": lifts.round(3).to_dict("records"),
        "best_day": best_day_check(df),
        "model": {k: round(getattr(report, k), 3) for k in ("r2", "baseline_r2", "mae_index", "baseline_mae_index", "spearman",
                                                        "top_fifth_index", "other_index")}
        | {"n_test": report.n_test, "importance": report.importance.head(6).round(4).to_dict("records")},
    }
    (ROOT / "reports" / "real_channels.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
