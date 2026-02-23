#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def _pick_excel_engine() -> str:
    try:
        import openpyxl  # noqa: F401

        return "openpyxl"
    except Exception:
        pass
    try:
        import xlsxwriter  # noqa: F401

        return "xlsxwriter"
    except Exception:
        raise RuntimeError(
            "Missing Excel writer dependency. Install one of: openpyxl, xlsxwriter."
        )


def _load_frequency_csv(path: Path, *, lowercase_skills: bool) -> pd.DataFrame:
    df = pd.read_csv(path)

    required = {"skill", "frequency"}
    missing = required - set(df.columns.str.lower())
    if missing:
        raise ValueError(f"{path}: missing required columns: {sorted(missing)}")

    # Normalize column names to expected casing.
    df.columns = [c.lower() for c in df.columns]
    df = df[["skill", "frequency"]].copy()

    df["skill"] = df["skill"].fillna("").astype(str).str.strip()
    if lowercase_skills:
        df["skill"] = df["skill"].str.lower()
    df = df[df["skill"] != ""].copy()

    df["frequency"] = pd.to_numeric(df["frequency"], errors="coerce").fillna(0)
    df["frequency"] = df["frequency"].astype(int)

    # Defensive: collapse duplicates if the input has repeated skills.
    df = df.groupby("skill", as_index=False)["frequency"].sum()

    return df


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Compare skill frequency distributions (old vs new) and write an Excel report."
        )
    )
    parser.add_argument(
        "--old",
        default="skills_frequency_old.csv",
        help="Path to old frequency CSV (default: skills_frequency_old.csv)",
    )
    parser.add_argument(
        "--new",
        default="skills_frequency_new.csv",
        help="Path to new frequency CSV (default: skills_frequency_new.csv)",
    )
    parser.add_argument(
        "--output",
        default="skills_frequency_old_vs_new.xlsx",
        help="Output Excel file path (default: skills_frequency_old_vs_new.xlsx)",
    )
    parser.add_argument(
        "--lowercase-skills",
        action="store_true",
        help="Lowercase skill names before comparison (optional).",
    )
    args = parser.parse_args()

    old_path = Path(args.old)
    new_path = Path(args.new)
    out_path = Path(args.output)

    old_df = _load_frequency_csv(old_path, lowercase_skills=args.lowercase_skills)
    new_df = _load_frequency_csv(new_path, lowercase_skills=args.lowercase_skills)

    merged = new_df.merge(
        old_df,
        on="skill",
        how="outer",
        suffixes=("_new", "_old"),
    ).fillna(0)

    # Ensure ints after fill.
    merged["frequency_new"] = merged["frequency_new"].astype(int)
    merged["frequency_old"] = merged["frequency_old"].astype(int)
    merged["delta"] = merged["frequency_new"] - merged["frequency_old"]

    total_old_terms = int(merged["frequency_old"].sum())
    total_new_terms = int(merged["frequency_new"].sum())
    net_change = int(total_new_terms - total_old_terms)

    report = merged.rename(
        columns={"frequency_old": "old_freq", "frequency_new": "new_freq"}
    )[["skill", "old_freq", "new_freq", "delta"]].sort_values(
        by=["delta", "new_freq", "skill"], ascending=[False, False, True]
    )

    summary = pd.DataFrame(
        [
            {
                "total_old_terms": total_old_terms,
                "total_new_terms": total_new_terms,
                "net_change": net_change,
            }
        ]
    )

    with pd.ExcelWriter(out_path, engine=_pick_excel_engine()) as writer:
        report.to_excel(writer, index=False, sheet_name="old_vs_new_freq")
        summary.to_excel(writer, index=False, sheet_name="summary")

    print(f"Wrote: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
