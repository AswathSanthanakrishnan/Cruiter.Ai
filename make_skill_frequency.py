#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import pandas as pd


def _term_frequency(series: pd.Series) -> Counter[str]:
    counts: Counter[str] = Counter()
    for cell in series.fillna("").astype(str):
        if not cell:
            continue
        for token in cell.split(","):
            token = token.strip()
            if not token:
                continue
            counts[token] += 1
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Create a frequency distribution from an extracted match column "
            "(comma-separated skills, duplicates allowed)."
        )
    )
    parser.add_argument(
        "--input",
        default="Final_stage_1_old_and_new /single_filtered_matched.csv",
        help="Input CSV path (default: Final_stage_1_old_and_new /single_filtered_matched.csv)",
    )
    parser.add_argument(
        "--column",
        default="Match 1",
        help="Match column name (default: Match 1)",
    )
    parser.add_argument(
        "--output",
        default="Final_stage_1_old_and_new /skills_frequency_new.csv",
        help="Output CSV path (default: Final_stage_1_old_and_new /skills_frequency_new.csv)",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    df = pd.read_csv(input_path, usecols=[args.column], keep_default_na=False)
    counts = _term_frequency(df[args.column])

    out = (
        pd.DataFrame({"skill": list(counts.keys()), "frequency": list(counts.values())})
        .sort_values(["frequency", "skill"], ascending=[False, True])
        .reset_index(drop=True)
    )
    out.to_csv(output_path, index=False)

    print(f"Wrote: {output_path}")
    print(f"Unique skills: {len(out):,}")
    print(f"Total extracted terms: {int(out['frequency'].sum()):,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
