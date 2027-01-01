"""What a creator's own earlier posts say about the next one.

On real channels this matters far more than title tricks or the weekday: a title that shares words
with the creator's past hits ("budget", "haul", a game's name) tends to do well again. Every value
for a post uses only posts published before it.
"""

from __future__ import annotations

import re
from collections import defaultdict, deque

import numpy as np
import pandas as pd

HISTORY_FEATURES = ["similar_titles", "strongest_word", "recent_form"]
# \w alone splits Devanagari and other Indian scripts at the vowel signs
WORD = re.compile(r"[\w\u0900-\u0DFF]{3,}")
WORD_PRIOR, RECENT, RECENT_PRIOR = 3, 5, 2


def words(title: str) -> set[str]:
    return set(WORD.findall(str(title).lower()))


class ChannelHistory:
    """Running record of one creator: how posts containing each title word performed."""

    def __init__(self):
        self.total, self.count = defaultdict(float), defaultdict(int)
        self.recent = deque(maxlen=RECENT)

    def features(self, title: str) -> dict:
        # A word seen once counts for little: its average is shrunk towards "typical" (0 on the log scale)
        known = [self.total[w] / (self.count[w] + WORD_PRIOR) for w in words(title) if w in self.count]
        return {
            "similar_titles": float(np.mean(known)) if known else 0.0,
            "strongest_word": max(known, key=abs) if known else 0.0,
            "recent_form": sum(self.recent) / (len(self.recent) + RECENT_PRIOR),
        }

    def add(self, title: str, log_index: float) -> None:
        if not np.isfinite(log_index):
            return
        log_index = float(np.clip(log_index, -4, 4))   # one runaway hit should not define a word
        for w in words(title):
            self.total[w] += log_index
            self.count[w] += 1
        self.recent.append(log_index)


def build(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, ChannelHistory]]:
    """(features of every post from the posts before it, each creator's history after the last post)"""
    histories: dict[str, ChannelHistory] = {}
    with np.errstate(divide="ignore"):
        log_index = np.log(df["performance_index"].to_numpy(dtype=float))
    rows = [{}] * len(df)
    for i in np.argsort(df["published_at"].to_numpy(), kind="stable"):
        channel = histories.setdefault(df["creator"].iat[i], ChannelHistory())
        rows[i] = channel.features(df["title"].iat[i])
        channel.add(df["title"].iat[i], log_index[i])
    return pd.DataFrame(rows, index=df.index, columns=HISTORY_FEATURES), histories


def for_drafts(drafts: pd.DataFrame, histories: dict[str, ChannelHistory]) -> pd.DataFrame:
    empty = ChannelHistory()
    rows = [histories.get(c, empty).features(t) for c, t in zip(drafts["creator"], drafts["title"], strict=True)]
    return pd.DataFrame(rows, index=drafts.index, columns=HISTORY_FEATURES)
