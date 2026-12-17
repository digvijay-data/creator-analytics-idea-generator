"""Command-line interface.

python -m creator_analytics.cli generate-data
python -m creator_analytics.cli report
python -m creator_analytics.cli ideas --creator "Masala Lab" -n 8 [--llm]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .data import load_csv
from .ideas import FORMAT_LABEL, generate_ideas, ideas_to_frame
from .model import PerformanceModel
from .synthetic import generate

DEFAULT_DATA = Path("data/creator_posts.csv")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        prog="creator-analytics", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate-data", help="Write the synthetic dataset to CSV")
    g.add_argument("--out", type=Path, default=DEFAULT_DATA)
    g.add_argument("--seed", type=int, default=42)

    r = sub.add_parser("report", help="Build charts and reports/RESULTS.md")
    r.add_argument("--data", type=Path, default=DEFAULT_DATA)
    r.add_argument("--out", type=Path, default=Path("reports"))

    i = sub.add_parser("ideas", help="Generate ranked content ideas for a creator")
    i.add_argument("--data", type=Path, default=DEFAULT_DATA)
    i.add_argument("--creator", required=True)
    i.add_argument("-n", type=int, default=8)
    i.add_argument("--llm", action="store_true", help="Use Claude (needs ANTHROPIC_API_KEY); falls back to rules")
    i.add_argument("--csv", type=Path, help="Also save ideas to this CSV")

    args = p.parse_args(argv)

    if args.cmd == "generate-data":
        df = generate(seed=args.seed)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out, index=False)
        print(f"Wrote {len(df):,} posts to {args.out}")

    elif args.cmd == "report":
        from .report import build_report

        res = build_report(load_csv(args.data), args.out)
        m = res["model"]
        print(f"Charts: {', '.join(res['figures'].values())}")
        print(f"Model R²={m.r2:.3f} (baseline {m.baseline_r2:.3f}), MAE={m.mae_index:.3f} (baseline {m.baseline_mae_index:.3f})")
        print(f"Wrote {args.out / 'RESULTS.md'}")

    elif args.cmd == "ideas":
        df = load_csv(args.data)
        if args.creator not in set(df["creator"]):
            raise SystemExit(f"Unknown creator. Choose from: {', '.join(sorted(df['creator'].unique()))}")
        model = PerformanceModel()
        model.fit(df)
        ideas, engine = generate_ideas(df, args.creator, model, n=args.n, use_llm=args.llm)
        print(f"\n{len(ideas)} ideas for {args.creator} (engine: {engine})\n")
        for k, idea in enumerate(ideas, 1):
            print(f"{k:>2}. {idea.title}")
            print(
                f"    {FORMAT_LABEL.get(idea.format, idea.format)} | post {idea.suggested_slot} | "
                f"predicted {idea.predicted_index:.2f}x typical"
            )
            print(f"    Why: {idea.rationale}\n")
        if args.csv:
            ideas_to_frame(ideas).to_csv(args.csv, index=False)
            print(f"Saved to {args.csv}")


if __name__ == "__main__":
    main()
