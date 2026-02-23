#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd


def _parse_match_cell(cell: str) -> set[str]:
    if not cell:
        return set()
    tokens = [t.strip().lower() for t in str(cell).split(",")]
    return {t for t in tokens if t}


def _normalize_title(title: str) -> str:
    if title is None:
        return ""
    normalized = str(title).strip().lower()
    normalized = " ".join(normalized.split())
    return normalized


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Compute java -> jobtitle co-occurrence + cosine similarity inside a Java cohort dataset."
        )
    )
    parser.add_argument(
        "--input",
        default="cosin similarity /java_data.csv",
        help="Input CSV (default: cosin similarity /java_data.csv)",
    )
    parser.add_argument(
        "--title-column",
        default="jobtitle",
        help="Job title column name (default: jobtitle)",
    )
    parser.add_argument(
        "--match-column",
        default="Match 1",
        help="Extracted match column name (default: Match 1)",
    )
    parser.add_argument(
        "--source-skill",
        default="java",
        help="Source skill token (default: java)",
    )
    parser.add_argument(
        "--min-cooccurrence",
        type=int,
        default=1,
        help="Minimum co-occurrence count to include a title (default: 1)",
    )
    parser.add_argument(
        "--output",
        default="cosin similarity /java_to_jobtitle_similarity.csv",
        help="Output CSV (default: cosin similarity /java_to_jobtitle_similarity.csv)",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    source_skill = str(args.source_skill).strip().lower()

    df = pd.read_csv(input_path)
    for col in (args.title_column, args.match_column):
        if col not in df.columns:
            raise SystemExit(
                f"Missing column {col!r} in {input_path}. Columns={list(df.columns)}"
            )

    df["_title_norm"] = df[args.title_column].fillna("").map(_normalize_title)
    df = df[df["_title_norm"] != ""].copy()

    skill_sets = df[args.match_column].fillna("").map(_parse_match_cell)
    df["_has_source"] = skill_sets.map(lambda s: source_skill in s)
    df = df[df["_has_source"]].copy()

    total_docs = int(len(df))
    if total_docs == 0:
        raise SystemExit(f"No rows contained the token {source_skill!r} in {args.match_column!r}.")

    counts = df["_title_norm"].value_counts()
    out = counts.rename_axis("similar_jobtitle").reset_index(name="cooccurrence")
    out["cooccurrence"] = out["cooccurrence"].astype(int)
    out = out[out["cooccurrence"] >= int(args.min_cooccurrence)].copy()

    out["similarity"] = out["cooccurrence"].map(lambda c: math.sqrt(c / total_docs))
    out.insert(0, "source_skill", source_skill)
    out = out.sort_values(
        by=["similarity", "cooccurrence", "similar_jobtitle"],
        ascending=[False, False, True],
    )

    out.to_csv(output_path, index=False)
    print(f"Rows (java cohort): {total_docs:,}")
    print(f"Unique titles: {len(out):,}")
    print(f"Wrote: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

