"""Does the recommended posting slot keep its promise on later posts?

For generated channels (each with the planted timing effects), pick the best slot from the first
70% of a creator's posts, then look at how the creator's last 30% did in that slot.

  python scripts/check_slots.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from creator_analytics import analysis  # noqa: E402
from creator_analytics.data import prepare  # noqa: E402
from creator_analytics.synthetic import generate  # noqa: E402

CHANNEL_SETS = 25


def raw_best(posts: pd.DataFrame, min_posts: int = 8) -> tuple[str, int, float] | None:
    """The usual approach: the cell with the highest past median."""
    cells = posts.assign(block=posts["hour"] // 3 * 3).groupby(["day_name", "block"])["performance_index"]
    table = cells.agg(["size", "median"]).query("size >= @min_posts")
    if table.empty:
        return None
    day, block = table["median"].idxmax()
    return day, int(block), float(table["median"].max())


def estimated_best(posts: pd.DataFrame, min_posts: int = 8) -> tuple[str, int, float] | None:
    slots = analysis.best_posting_slots(posts, top=1, min_posts=min_posts)
    if slots.empty:
        return None
    day, hours = slots.loc[0, "slot"].split(" ")
    return day, int(hours[:2]), float(slots.loc[0, "expected_index"])


def main():
    promised, later = {"raw": [], "estimate": []}, {"raw": [], "estimate": []}
    for seed in range(1000, 1000 + CHANNEL_SETS):
        for _, posts in prepare(generate(seed=seed)).groupby("creator"):
            cut = int(len(posts) * 0.7)
            past, future = posts.iloc[:cut], posts.iloc[cut:]
            for name, pick in (("raw", raw_best), ("estimate", estimated_best)):
                best = pick(past)
                if best is None:
                    continue
                day, block, value = best
                promised[name].append(value)
                later[name].append(future.loc[(future["day_name"] == day) & (future["hour"] // 3 * 3 == block),
                                              "performance_index"])
    typical = 1.0
    out = {"channel_sets": CHANNEL_SETS, "typical_post": typical}
    for name in promised:
        posts = np.concatenate([p.to_numpy() for p in later[name]])
        out[name] = {"channels": len(promised[name]), "promised_index": round(float(np.median(promised[name])), 2),
                     "later_index": round(float(np.median(posts)), 2), "later_posts": len(posts)}
    (ROOT / "reports" / "slot_check.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
