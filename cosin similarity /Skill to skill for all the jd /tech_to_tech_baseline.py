#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer


def _parse_match_cell(cell: str) -> set[str]:
    if not cell:
        return set()
    tokens = [t.strip().lower() for t in str(cell).split(",")]
    return {t for t in tokens if t}


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Baseline TECH→TECH model: binary co-occurrence + cosine similarity using a binary "
            "JD×skill matrix (no IDF, no popularity filtering, no additional normalization)."
        )
    )
    parser.add_argument(
        "--input",
        default="Final_stage_1_old_and_new /single_filtered_matched.csv",
        help="Input extracted CSV (default: Final_stage_1_old_and_new /single_filtered_matched.csv)",
    )
    parser.add_argument(
        "--match-column",
        default="Match 1",
        help="Extracted skill token column name (default: Match 1)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=50,
        help="Top neighbors to return per source_skill (default: 50)",
    )
    parser.add_argument(
        "--min-cooccurrence",
        type=int,
        default=1,
        help="Minimum co-occurrence required to include a target_skill (default: 1)",
    )
    parser.add_argument(
        "--output",
        default="cosin similarity /Skill to skill for all the jd /tech_to_tech_baseline_top50.csv",
        help=(
            "Output CSV path (default: cosin similarity /Skill to skill for all the jd /"
            "tech_to_tech_baseline_top50.csv)"
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute and print a short summary but do not write the output CSV.",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    df = pd.read_csv(input_path, usecols=[args.match_column], keep_default_na=False)
    input_rows = int(len(df))

    skill_sets: list[set[str]] = []
    for cell in df[args.match_column].astype(str):
        s = _parse_match_cell(cell)
        if s:
            skill_sets.append(s)

    if not skill_sets:
        raise SystemExit("No non-empty skill rows found in the Match column.")

    # Build JD×skill binary matrix.
    mlb = MultiLabelBinarizer(sparse_output=True)
    x = mlb.fit_transform(skill_sets)  # docs × skills
    skills = np.asarray(mlb.classes_, dtype=str)

    # Document frequency per skill (number of JDs containing the skill).
    df_skill = np.asarray(x.sum(axis=0)).ravel().astype(int)
    norms = np.sqrt(df_skill.astype(float))

    # Binary co-occurrence counts for all pairs.
    cooc = (x.T @ x).tocsr()  # skills × skills

    rows: list[dict[str, object]] = []
    top_k = int(args.top_k)
    min_cooc = int(args.min_cooccurrence)

    for i, source in enumerate(skills):
        start, end = cooc.indptr[i], cooc.indptr[i + 1]
        idx = cooc.indices[start:end]
        data = cooc.data[start:end].astype(int)

        if idx.size == 0:
            continue

        # Exclude self and apply min co-occurrence.
        mask = (idx != i) & (data >= min_cooc)
        if not np.any(mask):
            continue

        idx = idx[mask]
        data = data[mask]

        denom = norms[i] * norms[idx]
        sim = np.zeros_like(denom, dtype=float)
        nonzero = denom > 0
        sim[nonzero] = data[nonzero] / denom[nonzero]

        # Sort by similarity desc, then cooccurrence desc, then target_skill asc.
        order = np.lexsort((skills[idx], -data, -sim))
        chosen = order[:top_k]

        for j in chosen:
            rows.append(
                {
                    "source_skill": str(source),
                    "target_skill": str(skills[idx[j]]),
                    "cooccurrence": int(data[j]),
                    "similarity": float(sim[j]),
                }
            )

    out = pd.DataFrame(rows, columns=["source_skill", "target_skill", "cooccurrence", "similarity"])

    if args.dry_run:
        print("Input:", input_path)
        print("Input rows:", f"{input_rows:,}")
        print("Docs used (non-empty Match):", f"{x.shape[0]:,}")
        print("Unique skills:", f"{x.shape[1]:,}")
        print("Output rows:", f"{len(out):,}")
        if not out.empty:
            sample = out["source_skill"].iloc[0]
            print()
            print("Sample source_skill:", sample)
            print(out[out["source_skill"] == sample].head(10).to_string(index=False))
        return 0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False)

    print("Input:", input_path)
    print("Input rows:", f"{input_rows:,}")
    print("Docs used (non-empty Match):", f"{x.shape[0]:,}")
    print("Unique skills:", f"{x.shape[1]:,}")
    print("Output rows:", f"{len(out):,}")
    print("Wrote:", output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
