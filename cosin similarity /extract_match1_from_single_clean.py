#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


def compile_patterns(keywords: list[str]) -> list[re.Pattern]:
    patterns: list[re.Pattern] = []
    for keyword in keywords:
        keyword = str(keyword)
        try:
            if any(char in keyword for char in ["(", ")", "[", "]", "+", "*", "?", "^", "$", "|", "\\"]):
                pattern = re.compile(keyword, re.IGNORECASE)
            else:
                pattern = re.compile(r"\b" + re.escape(keyword) + r"\b", re.IGNORECASE)
        except re.error:
            pattern = re.compile(r"\b" + re.escape(keyword) + r"\b", re.IGNORECASE)
        patterns.append(pattern)
    return patterns


def extend_matches(
    matches_list: list[list[str]],
    text_series: pd.Series,
    patterns: list[re.Pattern],
    keywords: list[str],
) -> None:
    for pattern, keyword in zip(patterns, keywords, strict=True):
        counts = text_series.str.count(pattern)
        non_zero = counts[counts > 0]
        for idx, count in non_zero.items():
            matches_list[idx].extend([keyword] * int(count))


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Re-run skill extraction from raw single.csv and create a clean Match 1 column "
            "aligned by stable key (jobid)."
        )
    )
    parser.add_argument(
        "--input",
        default="single.csv",
        help="Raw input CSV path (default: single.csv)",
    )
    parser.add_argument(
        "--lib",
        default="singlelib.csv",
        help="Skill library CSV path (default: singlelib.csv)",
    )
    parser.add_argument(
        "--output",
        default="cosin similarity /single_filtered_matched_rerun_clean.csv",
        help="Output CSV path (default: cosin similarity /single_filtered_matched_rerun_clean.csv)",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    lib_path = Path(args.lib)
    output_path = Path(args.output)

    if not input_path.exists():
        raise SystemExit(f"Input file not found: {input_path}")
    if not lib_path.exists():
        raise SystemExit(f"Library file not found: {lib_path}")

    df_raw = pd.read_csv(input_path)
    required_cols = {"jobid", "jobdescription"}
    missing = required_cols - set(df_raw.columns)
    if missing:
        raise SystemExit(f"Input missing required columns: {sorted(missing)}")
    if df_raw["jobid"].isna().any():
        raise SystemExit("Input contains null jobid values; cannot perform stable-key alignment.")
    if df_raw["jobid"].duplicated().any():
        raise SystemExit("Input contains duplicate jobid values; expected unique jobid per row.")

    lib = pd.read_csv(lib_path)
    lib.columns = lib.columns.str.lower()
    for col in ["tag filter 1", "tag filter 2", "tag filter 3", "alt names 1", "alt names 2"]:
        if col not in lib.columns:
            raise SystemExit(f"Library missing required column: {col}")

    listname1 = lib["tag filter 1"].dropna().astype(str).tolist()
    listname2 = lib["tag filter 2"].dropna().astype(str).tolist()
    listname3 = lib["tag filter 3"].dropna().astype(str).tolist()
    altname1 = lib["alt names 1"].dropna().astype(str).tolist()
    altname2 = lib["alt names 2"].dropna().astype(str).tolist()

    text_series = df_raw["jobdescription"].fillna("").astype(str).str.lower()
    matches_list: list[list[str]] = [[] for _ in range(len(df_raw))]

    patterns1 = compile_patterns(listname1)
    patterns2 = compile_patterns(listname2)
    patterns3 = compile_patterns(listname3)

    extend_matches(matches_list, text_series, patterns1, listname1)

    listname2_out = []
    for i, kw in enumerate(listname2):
        alt = altname1[i] if i < len(altname1) and str(altname1[i]).strip() else kw
        listname2_out.append(alt)
    extend_matches(matches_list, text_series, patterns2, listname2_out)

    listname3_out = []
    for i, kw in enumerate(listname3):
        alt = altname2[i] if i < len(altname2) and str(altname2[i]).strip() else kw
        listname3_out.append(alt)
    extend_matches(matches_list, text_series, patterns3, listname3_out)

    extracted = pd.DataFrame(
        {
            "jobid": df_raw["jobid"].values,
            "Match 1": [",".join(m).strip(",") for m in matches_list],
        }
    )
    extracted["Match 1"] = extracted["Match 1"].str.replace(r",+", ",", regex=True)

    # Stable-key alignment: join on jobid instead of relying on row order.
    out = df_raw.drop(columns=["Match 1"], errors="ignore").merge(
        extracted, on="jobid", how="left", validate="one_to_one"
    )

    if len(out) != len(df_raw):
        raise SystemExit("Output row count mismatch after key-based merge.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False)

    print(f"Input rows: {len(df_raw):,}")
    print(f"Unique jobid: {df_raw['jobid'].nunique():,}")
    print(f"Output rows: {len(out):,}")
    print(f"Wrote: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
