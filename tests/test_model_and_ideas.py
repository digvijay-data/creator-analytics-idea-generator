import pandas as pd

from creator_analytics import ideas as ideas_mod
from creator_analytics.ideas import _draft_frame, build_context, generate_ideas, rule_based_ideas


def test_model_beats_baseline(model):
    rep = model.report
    assert rep.r2 > rep.baseline_r2 + 0.1
    assert rep.mae_index < rep.baseline_mae_index
    assert rep.spearman > 0.3


def test_model_prefers_good_packaging(model):
    good = {
        "title": "7 street food spots you must try in Delhi",
        "topic": "street food",
        "format": "short",
        "day_of_week": 5,
        "hour": 19,
        "thumbnail_has_face": True,
        "language": "Hinglish",
    }
    bad = {
        **good,
        "format": "carousel",
        "hour": 3,
        "day_of_week": 1,
        "thumbnail_has_face": False,
        "title": "Restaurant",
        "topic": "restaurant review",
        "language": "English",
    }
    scores = model.predict_index(_draft_frame([good, bad], "food"))
    assert scores[0] > 1.5 * scores[1]


def test_rule_based_ideas(df, model):
    ctx = build_context(df, "Masala Lab")
    out = rule_based_ideas(ctx, model, n=6)
    assert len(out) == 6
    assert len({i.title for i in out}) == 6
    assert all(i.source == "rules" and i.predicted_index > 0 for i in out)
    assert [i.predicted_index for i in out] == sorted((i.predicted_index for i in out), reverse=True)
    assert all(len(i.title) <= 70 for i in out)


def test_generate_without_key_uses_rules(df, model, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    out, engine = generate_ideas(df, "Byte Bazaar", model, n=4, use_llm=True)
    assert engine == "rules" and len(out) == 4


def test_llm_failure_falls_back(df, model, monkeypatch):
    monkeypatch.setattr(ideas_mod, "llm_available", lambda: True)

    def boom(*a, **k):
        raise ConnectionError("offline")

    monkeypatch.setattr(ideas_mod, "llm_ideas", boom)
    out, engine = generate_ideas(df, "FitDesi", model, n=3)
    assert engine == "rules" and len(out) == 3


def test_llm_reply_is_parsed_and_scored(df, model, monkeypatch):
    """Simulate a Claude reply without calling the API."""
    reply = (
        'Here you go:\n[{"title": "Protein paratha 3 ways for gym days", "topic": "high protein meals", '
        '"format": "reel", "hook": "how_to", "why": "rising topic"}, {"title": "Rs 50 street food challenge", '
        '"topic": "street food", "format": "tiktok", "hook": "challenge", "why": "budget angle"}]'
    )

    class Block:
        type, text = "text", reply

    class Resp:
        stop_reason, content = "end_turn", [Block()]

    class Client:
        class beta:
            class messages:
                @staticmethod
                def create(**kwargs):
                    assert kwargs["model"] == ideas_mod.DEFAULT_LLM_MODEL
                    return Resp()

    import anthropic

    monkeypatch.setattr(anthropic, "Anthropic", lambda: Client())
    monkeypatch.delenv("CREATOR_IDEAS_MODEL", raising=False)
    out = ideas_mod.llm_ideas(build_context(df, "Masala Lab"), model, n=5)
    assert len(out) == 2 and all(i.source == "llm" for i in out)
    assert {i.format for i in out} == {"reel", "short"}  # unknown format coerced


def test_ideas_to_frame(df, model):
    frame = ideas_mod.ideas_to_frame(rule_based_ideas(build_context(df, "Code Chai"), model, n=3))
    assert isinstance(frame, pd.DataFrame) and "format_label" in frame.columns
