#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd


def _normalize_jobtitle(title: object, mode: str) -> str:
    if title is None or (isinstance(title, float) and math.isnan(title)):  # type: ignore[arg-type]
        return ""
    s = str(title)
    if mode == "none":
        return s
    if mode == "strip":
        return s.strip()
    if mode == "lower_strip":
        return s.strip().lower()
    raise ValueError(f"Unknown jobtitle normalization mode: {mode}")


def _parse_skill_tokens(cell: object) -> set[str]:
    if cell is None or (isinstance(cell, float) and math.isnan(cell)):  # type: ignore[arg-type]
        return set()
    s = str(cell)
    if not s:
        return set()
    return {t.strip() for t in s.split(",") if t.strip()}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="JT → Skill: top-k by cosine similarity (binary JD-level co-occurrence)."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to extracted JD dataset CSV (must contain jobtitle and skills column).",
    )
    parser.add_argument("--jobtitle-col", default="jobtitle", help="Job title column name.")
    parser.add_argument(
        "--skills-col",
        default="Match 1",
        help="Comma-separated normalized skill tokens column name.",
    )
    parser.add_argument(
        "--jobtitle-normalization",
        choices=["lower_strip", "strip", "none"],
        default="lower_strip",
        help="How to normalize job titles before counting.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=50,
        help="Return top-k skills per job title by cosine similarity.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output CSV path.",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        raise SystemExit(f"Input file not found: {input_path}")
    if args.top_k <= 0:
        raise SystemExit("--top-k must be > 0")

    usecols = [args.jobtitle_col, args.skills_col]
    df = pd.read_csv(input_path, usecols=usecols)

    df_jt: Counter[str] = Counter()
    df_skill: Counter[str] = Counter()
    jt_skill_cooc: dict[str, Counter[str]] = defaultdict(Counter)

    for jt_raw, skills_raw in df.itertuples(index=False, name=None):
        jt = _normalize_jobtitle(jt_raw, args.jobtitle_normalization)
        if not jt:
            continue
        df_jt[jt] += 1

        skills = _parse_skill_tokens(skills_raw)
        for skill in skills:
            df_skill[skill] += 1
            jt_skill_cooc[jt][skill] += 1

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["jobtitle", "skill", "cooccurrence", "similarity"])

        for jt, skills_counter in jt_skill_cooc.items():
            jt_df = df_jt[jt]
            scored: list[tuple[float, int, str]] = []
            for skill, cooc in skills_counter.items():
                skill_df = df_skill.get(skill, 0)
                if not skill_df:
                    continue
                sim = cooc / math.sqrt(jt_df * skill_df)
                scored.append((sim, cooc, skill))

            # Rank by similarity desc, tie-break by cooccurrence desc, then skill asc.
            scored.sort(key=lambda x: (-x[0], -x[1], x[2]))
            for sim, cooc, skill in scored[: args.top_k]:
                w.writerow([jt, skill, cooc, f"{sim:.12f}"])

    print(f"Input: {input_path}")
    print(f"Job titles: {len(df_jt)} | Skills: {len(df_skill)} | top_k={args.top_k}")
    print(f"Output: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

