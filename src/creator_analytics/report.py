"""Static report: PNG charts + a Markdown results summary (used in the README)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from . import analysis  # noqa: E402
from .ideas import FORMAT_LABEL, generate_ideas  # noqa: E402
from .model import PerformanceModel  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax, title: str, subtitle: str | None = None):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK_2, length=0)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=13, color=INK, fontweight="bold", pad=22 if subtitle else 10)
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9.5, color=INK_2)


def _hbar(ax, labels, values, fmt="{:.2f}x", ref=None):
    colors = [BLUE if (ref is None or v >= ref) else ORANGE for v in values]
    bars = ax.barh(labels, values, color=colors, height=0.6)
    ax.invert_yaxis()
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    span = max(abs(v) for v in values) or 1
    for b, v in zip(bars, values, strict=True):
        x = b.get_width()
        ax.text(
            x + (0.01 * span if x >= 0 else -0.01 * span),
            b.get_y() + b.get_height() / 2,
            fmt.format(v),
            va="center",
            ha="left" if x >= 0 else "right",
            fontsize=9,
            color=INK,
        )
    if ref is not None:
        ax.axvline(ref, color=INK_2, linewidth=1, linestyle="--")


def build_report(df: pd.DataFrame, out_dir: str | Path = "reports", seed: int = 0) -> dict:
    out = Path(out_dir)
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.dpi": 110})
    paths = {}

    # 1. Format performance
    fmt = analysis.format_performance(df)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    _hbar(ax, [FORMAT_LABEL.get(f, f) for f in fmt["format"]], fmt["median_index"].tolist(), ref=1.0)
    _style(ax, "Short-form formats out-reach long videos", "Median performance index (1.0 = creator's typical post)")
    paths["format"] = _save(fig, fig_dir / "format_performance.png")

    # 2. Posting heatmap
    heat = analysis.posting_heatmap(df)
    fig, ax = plt.subplots(figsize=(9, 4))
    im = ax.imshow(heat.values, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(heat.columns)), heat.columns, fontsize=9)
    ax.set_yticks(range(len(heat.index)), heat.index, fontsize=9)
    for i in range(heat.shape[0]):
        for j in range(heat.shape[1]):
            v = heat.values[i, j]
            if pd.notna(v):
                ax.text(
                    j,
                    i,
                    f"{v:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if v > heat.values[~pd.isna(heat.values)].mean() + 0.1 else INK,
                )
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, colors=INK_2)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.outline.set_visible(False)
    ax.set_title(
        "Evenings win, and Saturday evening is the best slot of the week",
        loc="left",
        fontsize=13,
        color=INK,
        fontweight="bold",
        pad=22,
    )
    ax.text(0, 1.02, "Median performance index by day and 3-hour block (IST)", transform=ax.transAxes, fontsize=9.5, color=INK_2)
    paths["heatmap"] = _save(fig, fig_dir / "posting_heatmap.png")

    # 3. Packaging lifts
    lifts = analysis.title_feature_lift(df)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    labels = [f"{r.feature}  {r.lift:+.0%}" for r in lifts.itertuples()]   # beside the name, clear of the range lines
    _hbar(ax, labels, (lifts["lift"] * 100).tolist(), fmt="", ref=0)
    y = range(len(lifts))
    spread = [(lifts["lift"] - lifts["low"]) * 100, (lifts["high"] - lifts["lift"]) * 100]
    ax.errorbar(lifts["lift"] * 100, list(y), xerr=spread, fmt="none", ecolor=INK_2, elinewidth=1.2, capsize=3)
    _style(ax, "Packaging and timing choices that lift views", "Change in median performance index, with the 95% range")
    paths["lifts"] = _save(fig, fig_dir / "feature_lift.png")

    # 4. Topic opportunity map (top topics per niche)
    topics = analysis.topic_performance(df)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(
        topics["momentum"] * 100,
        topics["median_index"],
        s=topics["posts"] * 1.2,
        color=BLUE,
        alpha=0.75,
        edgecolor="white",
        linewidth=1.5,
    )
    ax.axhline(1, color=INK_2, lw=1, ls="--")
    ax.axvline(0, color=INK_2, lw=1, ls="--")
    label = pd.concat(
        [topics.nlargest(6, "median_index"), topics.nlargest(5, "momentum"), topics.nsmallest(3, "median_index")]
    ).drop_duplicates("topic")
    for _, r in label.iterrows():
        ax.annotate(
            r["topic"],
            (r["momentum"] * 100, r["median_index"]),
            xytext=(6, 4),
            textcoords="offset points",
            fontsize=8.5,
            color=INK,
        )
    ax.set_xlabel("Momentum: change in median index, last 6 months vs before (%)", color=INK_2, fontsize=9)
    ax.grid(color=GRID, linewidth=0.8)
    _style(ax, "Topic opportunity map", "Top-right = strong and rising. Bubble size = number of posts")
    ax.spines["left"].set_visible(False)
    paths["topics"] = _save(fig, fig_dir / "topic_opportunity.png")

    # 5. Monthly views (all creators)
    monthly = df.groupby("month")["views"].sum() / 1e6
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.plot(monthly.index, monthly.values, color=BLUE, lw=2)
    ax.fill_between(monthly.index, monthly.values, color=BLUE, alpha=0.08)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_ylabel("Views (millions)", color=INK_2, fontsize=9)
    ax.set_ylim(bottom=0)
    _style(ax, "Monthly views across the 8 creators", "Sum of views of posts published that month")
    paths["monthly"] = _save(fig, fig_dir / "monthly_views.png")

    # 6. Model
    model = PerformanceModel()
    rep = model.fit(df)
    imp = rep.importance.head(8)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    _hbar(ax, imp["feature"].tolist(), imp["importance"].tolist(), fmt="{:.3f}")
    _style(ax, "What drives the model's predictions", "Permutation importance (drop in R² on the held-out period)")
    paths["importance"] = _save(fig, fig_dir / "feature_importance.png")

    # Results markdown
    leaders = analysis.creator_leaderboard(df)
    first_creator = leaders.iloc[0]["creator"]
    ideas, engine = generate_ideas(
        df, "Masala Lab" if "Masala Lab" in set(df["creator"]) else first_creator, model, n=6, use_llm=False, seed=seed
    )
    md = _results_markdown(df, fmt, lifts, topics, leaders, rep, ideas)
    (out / "RESULTS.md").write_text(md, encoding="utf-8")
    return {"figures": paths, "model": rep, "ideas": ideas, "markdown": md}


def _save(fig, path: Path) -> str:
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)
    return str(path)


def _results_markdown(df, fmt, lifts, topics, leaders, rep, ideas) -> str:
    k = analysis.kpi_summary(df)
    slots = analysis.best_posting_slots(df)
    lines = [
        "# Results",
        "",
        f"Dataset: {k['posts']:,} posts from {df['creator'].nunique()} creators, "
        f"{df['published_at'].min():%b %Y} to {df['published_at'].max():%b %Y}. "
        f"{k['total_views'] / 1e6:,.1f}M views in total, {k['viral_posts']} viral outliers detected.",
        "",
        "## Formats",
        "",
        "| Format | Posts | Median index | Followers per 1k views |",
        "|---|---:|---:|---:|",
        *[
            f"| {FORMAT_LABEL.get(r.format, r.format)} | {r.posts} | {r.median_index:.2f} | {r.followers_per_1k:.2f} |"
            for r in fmt.itertuples()
        ],
        "",
        "## Packaging and timing lifts",
        "",
        "| Feature | Posts with it | Lift | 95% range | |",
        "|---|---:|---:|---:|---|",
        *[
            f"| {r.feature} | {r.posts_with} | {r.lift:+.1%} | {r.low:+.0%} to {r.high:+.0%} | {'clear' if r.clear else 'could be chance'} |"
            for r in lifts.itertuples()
        ],
        "",
        "Best posting slots, with the lift to expect from new posts: "
        + ", ".join(f"{r.slot} ({r.expected_index:.2f}x, past median {r.median_index:.2f}x)" for r in slots.itertuples())
        + ".",
        "",
        "## Top topics",
        "",
        "| Niche | Topic | Posts | Median index | Momentum |",
        "|---|---|---:|---:|---:|",
        *[
            f"| {r.niche} | {r.topic} | {r.posts} | {r.median_index:.2f} | {r.momentum:+.0%} |"
            for r in topics.head(10).itertuples()
        ],
        "",
        "## Creators",
        "",
        "| Creator | Niche | Posts | Total views | Median views | Engagement | Views growth |",
        "|---|---|---:|---:|---:|---:|---:|",
        *[
            f"| {r.creator} | {r.niche} | {r.posts} | {r.total_views / 1e6:.1f}M | {r.median_views:,.0f} | {r.engagement_rate:.1%} | {r.views_growth:+.0%} |"
            for r in leaders.itertuples()
        ],
        "",
        "## Performance model",
        "",
        f"Trained on {rep.n_train:,} posts, tested on the {rep.n_test:,} most recent posts (from {rep.test_start}).",
        "",
        "| Metric | Model | Baseline (median) |",
        "|---|---:|---:|",
        f"| R² on log index | {rep.r2:.3f} | {rep.baseline_r2:.3f} |",
        f"| MAE on index | {rep.mae_index:.3f} | {rep.baseline_mae_index:.3f} |",
        f"| Spearman rank correlation | {rep.spearman:.3f} | - |",
        "",
        "## Sample ideas (rules engine, Masala Lab)",
        "",
        "| Title | Format | Predicted index |",
        "|---|---|---:|",
        *[f"| {i.title} | {FORMAT_LABEL.get(i.format, i.format)} | {i.predicted_index:.2f} |" for i in ideas],
        "",
    ]
    return "\n".join(lines)
