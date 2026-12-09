"""Build a score cutoff table: approval rate and bad rate at fixed score thresholds.

Policy simulated: approve an application when its predicted default probability is at
or below the cutoff. Bad rate is the observed default rate among approved applications.
Only aggregate counts and rates are written; no per-case predictions are copied.
"""

import argparse
from pathlib import Path

import pandas as pd

# Fixed probability grid chosen in advance, not derived from holdout quantiles.
DEFAULT_CUTOFFS = [
    0.010, 0.0125, 0.015, 0.0175, 0.020, 0.025, 0.030,
    0.040, 0.050, 0.075, 0.100, 0.150, 0.200, 1.000,
]


def cutoff_table(predictions, cutoffs=DEFAULT_CUTOFFS, score_column="score"):
    rows = []
    for mode, part in predictions.groupby("mode", sort=True):
        total = len(part)
        for cutoff in sorted(cutoffs):
            approved = part[part[score_column] <= cutoff]
            bads = int(approved.target.sum())
            rows.append(
                {
                    "mode": mode,
                    "model_version": ",".join(sorted(part.model_version.unique())),
                    "score_cutoff": cutoff,
                    "applications": total,
                    "approved": len(approved),
                    "approval_rate": len(approved) / total if total else None,
                    "approved_bads": bads,
                    "bad_rate": bads / len(approved) if len(approved) else None,
                }
            )
    return pd.DataFrame(rows)


def to_markdown(table, weeks, score_column):
    lines = [
        "# Score cutoff table",
        "",
        f"Source: `predictions.parquet`, retrospective holdout weeks {weeks[0]}–{weeks[1]}, "
        f"`{score_column}` column (raw, uncalibrated model probability).",
        "Rule: approve when score ≤ cutoff. Bad rate = observed default rate among approved "
        "applications. Empty bad rate means no applications were approved.",
        "",
    ]
    for mode, part in table.groupby("mode", sort=True):
        lines += [
            f"## {mode} (model `{part.model_version.iloc[0]}`)",
            "",
            "| Score cutoff | Approved | Approval rate | Approved bads | Bad rate |",
            "|---:|---:|---:|---:|---:|",
        ]
        for row in part.itertuples():
            bad_rate = "" if pd.isna(row.bad_rate) else f"{row.bad_rate:.2%}"
            lines.append(
                f"| ≤ {row.score_cutoff:g} | {row.approved:,} / {row.applications:,} "
                f"| {row.approval_rate:.2%} | {row.approved_bads:,} | {bad_rate} |"
            )
        lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", help="Path to predictions.parquet")
    parser.add_argument("output_dir", help="Directory for cutoff_table.csv and cutoff_table.md")
    parser.add_argument("--score-column", default="score")
    args = parser.parse_args()
    predictions = pd.read_parquet(args.predictions)
    table = cutoff_table(predictions, score_column=args.score_column)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / "cutoff_table.csv", index=False, float_format="%.6f")
    weeks = int(predictions.WEEK_NUM.min()), int(predictions.WEEK_NUM.max())
    (output / "cutoff_table.md").write_text(to_markdown(table, weeks, args.score_column))
    print(to_markdown(table, weeks, args.score_column))


if __name__ == "__main__":
    main()
