#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def _norm_skill(value: object) -> str:
    return str(value).strip().lower()


def _load_idf_proxy(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, keep_default_na=False)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    if "skill" not in df.columns:
        raise ValueError(f"{path}: missing required column 'skill'")

    # The proxy file is expected to have an "ALL TF" column (popularity count).
    if "all_tf" not in df.columns:
        raise ValueError(f"{path}: missing required column 'ALL TF' (normalized to 'all_tf')")

    df = df[["skill", "all_tf"]].copy()
    df["skill"] = df["skill"].map(_norm_skill)
    df["all_tf"] = pd.to_numeric(df["all_tf"], errors="coerce")

    # IMPORTANT: this file can contain many duplicate rows per skill (same all_tf repeated).
    # We must not sum duplicates; we just need a unique mapping skill -> all_tf.
    df = df.drop_duplicates(subset=["skill"], keep="first").copy()
    df = df.rename(columns={"all_tf": "idf_proxy"})

    return df


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Join ALL TF (proxy popularity/IDF penalty) onto BOTH source_skill and target_skill, "
            "then compute weighted co-occurrence using dual proxy values."
        )
    )
    parser.add_argument(
        "--baseline",
        default="cosin similarity /Skill to skill for all the jd /tech_to_tech_baseline_top50.csv",
        help="Baseline CSV path (default: cosin similarity /Skill to skill for all the jd /tech_to_tech_baseline_top50.csv)",
    )
    parser.add_argument(
        "--idf-proxy",
        default="cosin similarity /Skill to skill for all the jd /IDF proxy.csv",
        help="IDF proxy CSV path (default: cosin similarity /Skill to skill for all the jd /IDF proxy.csv)",
    )
    parser.add_argument(
        "--mode",
        choices=["sqrt", "product"],
        default="product",
        help=(
            "How to combine dual proxy values. "
            "'product' = cooccurrence / (idf_source * idf_target) (Don's Slack suggestion). "
            "'sqrt' = cooccurrence / sqrt(idf_source * idf_target). "
            "(default: product)"
        ),
    )
    parser.add_argument(
        "--output",
        default="cosin similarity /Skill to skill for all the jd /tech_to_tech_baseline_top50_with_dual_idf_proxy.csv",
        help="Output CSV path (default: cosin similarity /Skill to skill for all the jd /tech_to_tech_baseline_top50_with_dual_idf_proxy.csv)",
    )
    args = parser.parse_args()

    baseline_path = Path(args.baseline)
    idf_path = Path(args.idf_proxy)
    out_path = Path(args.output)

    baseline = pd.read_csv(baseline_path, keep_default_na=False)
    expected = {"source_skill", "target_skill", "cooccurrence", "similarity"}
    missing = expected - set(baseline.columns)
    if missing:
        raise SystemExit(f"{baseline_path}: missing required columns: {sorted(missing)}")

    idf = _load_idf_proxy(idf_path)

    out = baseline.copy()
    out["source_skill"] = out["source_skill"].map(_norm_skill)
    out["target_skill"] = out["target_skill"].map(_norm_skill)

    out = out.merge(
        idf.rename(columns={"skill": "source_skill", "idf_proxy": "idf_source"}),
        on="source_skill",
        how="left",
    )
    out = out.merge(
        idf.rename(columns={"skill": "target_skill", "idf_proxy": "idf_target"}),
        on="target_skill",
        how="left",
    )

    cooc = pd.to_numeric(out["cooccurrence"], errors="coerce")
    idf_source = pd.to_numeric(out["idf_source"], errors="coerce")
    idf_target = pd.to_numeric(out["idf_target"], errors="coerce")

    prod = idf_source * idf_target
    if args.mode == "sqrt":
        denom = np.sqrt(prod.where(prod > 0))
    else:
        denom = prod.where(prod > 0)

    out["co_dual_idf"] = cooc / denom

    out = out[
        [
            "source_skill",
            "target_skill",
            "cooccurrence",
            "similarity",
            "idf_source",
            "idf_target",
            "co_dual_idf",
        ]
    ].copy()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)

    print("Baseline:", baseline_path)
    print("IDF proxy:", idf_path)
    print("Mode:", args.mode)
    print("Rows:", f"{len(out):,}")
    print("Missing idf_source:", int(out["idf_source"].isna().sum()))
    print("Missing idf_target:", int(out["idf_target"].isna().sum()))
    print("Wrote:", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

