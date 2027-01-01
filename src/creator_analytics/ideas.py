"""Content idea generator.

Two engines share one scoring step:

* **Rules engine (always available, no API key):** picks high-performing and
  rising topics from the niche, the creator's best format and posting slot, and
  writes titles using the packaging patterns that the data says work.
* **LLM engine (optional):** sends the same analytics summary to Claude and asks
  for fresher, more creative ideas. Enabled when ``ANTHROPIC_API_KEY`` is set;
  any failure falls back to the rules engine.

Every idea, from either engine, is scored by the trained ``PerformanceModel`` so
the creator sees an expected performance index (1.0 = a typical post) and why.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from . import analysis
from .data import DAY_NAMES, add_features
from .model import PerformanceModel

DEFAULT_LLM_MODEL = "claude-opus-5-5"

HOOKS = {
    "number": [
        "{n} {t} ideas that actually work in 2026",
        "{n} {t} mistakes I wish I knew earlier",
        "I tested {n} {t} hacks so you don't have to",
        "{n} {t} tips nobody tells beginners",
    ],
    "question": [
        "Is {t} really worth it in 2026? My honest take?",
        "Why is everyone suddenly talking about {t}?",
        "What happens if you try {t} for 30 days?",
    ],
    "how_to": [
        "How to get started with {t} on a small budget",
        "{t}: the simple step-by-step guide for 2026",
    ],
}
FORMAT_LABEL = {
    "long_video": "YouTube long video",
    "short": "YouTube Short",
    "reel": "Instagram Reel",
    "carousel": "Instagram carousel",
}


@dataclass
class Idea:
    title: str
    topic: str
    format: str
    suggested_slot: str
    hook: str
    predicted_index: float
    rationale: str
    source: str = "rules"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["format_label"] = FORMAT_LABEL.get(self.format, self.format)
        return d


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _fit_title(title: str) -> str:
    title = title[0].upper() + title[1:]
    return title if len(title) <= 70 else title[:67].rstrip() + "..."


def _draft_frame(rows: list[dict], niche: str, creator: str = "draft") -> pd.DataFrame:
    """Turn draft ideas into the feature frame the model expects."""
    base = pd.Timestamp("2026-01-05")  # a Monday
    recs = []
    for r in rows:
        ts = base + pd.Timedelta(days=int(r["day_of_week"]), hours=int(r["hour"]))
        recs.append(
            {
                "post_id": "draft",
                "creator": creator,
                "niche": niche,
                "format": r["format"],
                "topic": r["topic"],
                "title": r["title"],
                "published_at": ts,
                "language": r.get("language", "Hinglish"),
                "thumbnail_has_face": r.get("thumbnail_has_face", True),
                "views": 1.0,
                "likes": 0,
                "comments": 0,
                "shares": 0,
                "saves": 0,
                "followers_gained": 0,
            }
        )
    return add_features(pd.DataFrame(recs))


def _best_slot(df: pd.DataFrame) -> tuple[int, int, str]:
    slots = analysis.best_posting_slots(df, top=1, min_posts=10)
    if slots.empty:
        return 2, 19, "Wed 18:00-21:00"
    label = slots.iloc[0]["slot"]
    if " " not in label:   # dates without times: recommend the day only
        return DAY_NAMES.index(label), 0, label
    day, hours = label.split(" ")
    return DAY_NAMES.index(day), int(hours[:2]) + 1, label


def build_context(df: pd.DataFrame, creator: str) -> dict:
    """Compact analytics summary used by both engines (and sent to the LLM)."""
    own = analysis.filter_creator(df, creator)
    niche = own["niche"].mode().iat[0] if len(own) else df["niche"].mode().iat[0]
    niche_df = df[df["niche"] == niche]
    topics = analysis.topic_performance(niche_df, min_posts=5)
    own_share = own["topic"].value_counts(normalize=True)
    topics["creator_share"] = topics["topic"].map(own_share).fillna(0.0)
    fmt = analysis.format_performance(own if len(own) >= 40 else niche_df)
    lifts = analysis.title_feature_lift(own if len(own) >= 80 else niche_df)
    day, hour, slot_label = _best_slot(own if len(own) >= 60 else niche_df)
    return {
        "creator": creator,
        "niche": niche,
        "topics": topics,
        "formats": fmt,
        "lifts": lifts,
        "best_day": day,
        "best_hour": hour,
        "best_slot": slot_label,
        "top_titles": analysis.top_posts(own if len(own) else niche_df, 8)["title"].tolist(),
    }


# --------------------------------------------------------------------------- #
# Rules engine
# --------------------------------------------------------------------------- #
def rule_based_ideas(ctx: dict, model: PerformanceModel, n: int = 10, seed: int = 0) -> list[Idea]:
    rng = np.random.default_rng(seed)
    topics = ctx["topics"].copy()
    momentum = topics["momentum"].clip(-0.5, 1.0)
    # Opportunity: strong + rising topics the creator has not over-used yet.
    topics["opportunity"] = topics["median_index"] * (1 + 0.5 * momentum) * (1.15 - topics["creator_share"])
    topics = topics.sort_values("opportunity", ascending=False).head(max(4, n // 2 + 2))
    formats = ctx["formats"]["format"].head(2).tolist() or ["short"]

    drafts = []
    for _, t in topics.iterrows():
        for fmt in formats:
            for hook, templates in HOOKS.items():
                tpl = templates[rng.integers(len(templates))]
                title = _fit_title(tpl.format(t=t["topic"], n=int(rng.choice([5, 7, 10]))))
                drafts.append(
                    {
                        "title": title,
                        "topic": t["topic"],
                        "format": fmt,
                        "hook": hook,
                        "day_of_week": ctx["best_day"],
                        "hour": ctx["best_hour"],
                        "momentum": t["momentum"],
                        "topic_index": t["median_index"],
                    }
                )
    feats = _draft_frame(drafts, ctx["niche"], ctx["creator"])
    scores = model.predict_index(feats)

    ideas, seen, titles = [], set(), set()
    for i in np.argsort(-scores):
        d = drafts[i]
        key = (d["topic"], d["format"])
        if key in seen or d["title"] in titles:
            continue
        seen.add(key)
        titles.add(d["title"])
        trend = "rising" if d["momentum"] > 0.05 else "falling" if d["momentum"] < -0.05 else "steady"
        why = (
            f"'{d['topic']}' runs at {d['topic_index']:.2f}x a typical post in {ctx['niche']} and is {trend} "
            f"({d['momentum']:+.0%} in the last 6 months). {FORMAT_LABEL.get(d['format'], d['format'])} is a top format; "
            f"{d['hook'].replace('_', '-')} hook; post {ctx['best_slot']}."
        )
        ideas.append(Idea(d["title"], d["topic"], d["format"], ctx["best_slot"], d["hook"], float(scores[i]), why, "rules"))
        if len(ideas) >= n:
            break
    return ideas


# --------------------------------------------------------------------------- #
# LLM engine (optional)
# --------------------------------------------------------------------------- #
def llm_available() -> bool:
    if not os.getenv("ANTHROPIC_API_KEY"):
        return False
    try:
        import anthropic  # noqa: F401
    except ImportError:
        return False
    return True


def _llm_prompt(ctx: dict, n: int) -> str:
    topics = ctx["topics"].head(10)[["topic", "median_index", "momentum", "creator_share"]].round(2).to_dict("records")
    formats = ctx["formats"][["format", "median_index", "followers_per_1k"]].round(2).to_dict("records")
    lifts = ctx["lifts"][ctx["lifts"]["clear"]][["feature", "lift"]].round(2).to_dict("records")
    return (
        f"You are a content strategist for Indian creators. Creator: {ctx['creator']} (niche: {ctx['niche']}).\n"
        "Analytics from their channel and niche (median_index = views vs a typical post, 1.0 = typical; "
        "momentum = change over the last 6 months; creator_share = how often they already cover it):\n"
        f"TOPICS: {json.dumps(topics)}\nFORMATS: {json.dumps(formats)}\nPACKAGING LIFTS: {json.dumps(lifts)}\n"
        f"BEST SLOT: {ctx['best_slot']}\nTHEIR TOP TITLES: {json.dumps(ctx['top_titles'])}\n\n"
        f"Suggest {n} specific, non-generic content ideas that use these insights. Titles 40-65 characters, "
        "Hinglish-friendly where natural. Allowed formats: long_video, short, reel, carousel.\n"
        'Reply with only a JSON array of objects with keys "title", "topic", "format", "hook", "why".'
    )


def _parse_json_array(text: str) -> list[dict]:
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if not match:
        raise ValueError("No JSON array in model reply")
    items = json.loads(match.group(0))
    return [i for i in items if isinstance(i, dict) and i.get("title")]


def llm_ideas(ctx: dict, model: PerformanceModel, n: int = 10, llm_model: str | None = None) -> list[Idea]:
    """Ask Claude for ideas, then score them with the performance model. Raises on failure."""
    import anthropic

    client = anthropic.Anthropic()
    response = client.beta.messages.create(
        model=llm_model or os.getenv("CREATOR_IDEAS_MODEL", DEFAULT_LLM_MODEL),
        max_tokens=16000,
        output_config={"effort": "low"},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        messages=[{"role": "user", "content": _llm_prompt(ctx, n)}],
    )
    if response.stop_reason == "refusal":
        raise RuntimeError("The model declined the request")
    text = "".join(b.text for b in response.content if b.type == "text")
    items = _parse_json_array(text)[:n]

    drafts = [
        {
            "title": _fit_title(str(it["title"])),
            "topic": str(it.get("topic", "other")),
            "format": it.get("format") if it.get("format") in FORMAT_LABEL else "short",
            "day_of_week": ctx["best_day"],
            "hour": ctx["best_hour"],
        }
        for it in items
    ]
    scores = model.predict_index(_draft_frame(drafts, ctx["niche"], ctx["creator"]))
    ideas = [
        Idea(
            d["title"],
            d["topic"],
            d["format"],
            ctx["best_slot"],
            str(it.get("hook", "")),
            float(s),
            str(it.get("why", "")),
            "llm",
        )
        for d, it, s in zip(drafts, items, scores, strict=True)
    ]
    return sorted(ideas, key=lambda i: -i.predicted_index)


def generate_ideas(
    df: pd.DataFrame, creator: str, model: PerformanceModel, n: int = 10, use_llm: bool | None = None, seed: int = 0
) -> tuple[list[Idea], str]:
    """Return (ideas, engine_used). ``use_llm=None`` means 'use it if a key is set'."""
    ctx = build_context(df, creator)
    want_llm = llm_available() if use_llm is None else (use_llm and llm_available())
    if want_llm:
        try:
            return llm_ideas(ctx, model, n), "llm"
        except Exception as exc:  # network, auth, parsing: never break the app
            print(f"[ideas] LLM engine failed ({type(exc).__name__}: {exc}); using rules engine.")
    return rule_based_ideas(ctx, model, n, seed), "rules"


def ideas_to_frame(ideas: list[Idea]) -> pd.DataFrame:
    return pd.DataFrame([i.to_dict() for i in ideas])
