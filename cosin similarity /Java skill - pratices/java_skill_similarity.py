#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.preprocessing import MultiLabelBinarizer


def _parse_match_cell(cell: str) -> set[str]:
    if not cell:
        return set()
    tokens = [t.strip().lower() for t in str(cell).split(",")]
    return {t for t in tokens if t}


def _build_binary_matrix(skill_sets: list[set[str]]):
    mlb = MultiLabelBinarizer(sparse_output=True)
    x = mlb.fit_transform(skill_sets)  # docs x skills (CSR)
    skills = list(mlb.classes_)
    return x, skills


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Compute source_skill -> all other skills using co-occurrence and TF-IDF weighted cosine "
            "similarity from an extracted Match column."
        )
    )
    parser.add_argument(
        "--input",
        default="cosin similarity /java_data.csv",
        help="Input CSV (default: cosin similarity /java_data.csv)",
    )
    parser.add_argument(
        "--match-column",
        default="Match 1",
        help="Name of the extracted match column (default: Match 1)",
    )
    parser.add_argument(
        "--source-skill",
        default="java",
        help="Anchor/source skill (default: java)",
    )
    parser.add_argument(
        "--min-cooccurrence",
        type=int,
        default=1,
        help="Minimum co-occurrence count to include a skill (default: 1)",
    )
    parser.add_argument(
        "--output",
        default="cosin similarity /java_skill_to_skill_tfidf.csv",
        help="Output CSV (default: cosin similarity /java_skill_to_skill_tfidf.csv)",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    source_skill = str(args.source_skill).strip().lower()

    df = pd.read_csv(input_path)
    if args.match_column not in df.columns:
        raise SystemExit(
            f"Missing column {args.match_column!r} in {input_path}. Columns={list(df.columns)}"
        )

    skill_sets_all = df[args.match_column].fillna("").map(_parse_match_cell).tolist()

    # Only keep rows that contain the exact token (avoids substring issues like javascript).
    skill_sets = [s for s in skill_sets_all if source_skill in s]
    dropped = len(skill_sets_all) - len(skill_sets)
    if not skill_sets:
        raise SystemExit(f"No rows contained the token {source_skill!r} in {args.match_column!r}.")

    x_bin, skills = _build_binary_matrix(skill_sets)

    try:
        source_idx = skills.index(source_skill)
    except ValueError:
        raise SystemExit(f"Source skill {source_skill!r} not found in skills vocabulary.")

    # Co-occurrence count: number of docs containing both skills (binary dot product).
    x_source_bin = x_bin[:, source_idx]
    cooc = (x_source_bin.T @ x_bin).toarray().ravel().astype(int)

    # TF-IDF + cosine similarity between skill columns.
    tfidf = TfidfTransformer(norm="l2", use_idf=True, smooth_idf=True)
    x_tfidf = tfidf.fit_transform(x_bin)

    x_source = x_tfidf[:, source_idx]
    dots = (x_source.T @ x_tfidf).toarray().ravel()

    col_norms = np.sqrt(x_tfidf.multiply(x_tfidf).sum(axis=0)).A1
    denom = (col_norms[source_idx] * col_norms)
    similarity = np.zeros_like(dots, dtype=float)
    nonzero = denom > 0
    similarity[nonzero] = dots[nonzero] / denom[nonzero]

    out = pd.DataFrame(
        {
            "source_skill": source_skill,
            "similar_skill": skills,
            "similarity": similarity,
            "cooccurrence": cooc,
        }
    )
    out = out[out["similar_skill"] != source_skill].copy()
    out = out[out["cooccurrence"] >= int(args.min_cooccurrence)].copy()
    out = out.sort_values(
        by=["similarity", "cooccurrence", "similar_skill"],
        ascending=[False, False, True],
    )

    out.to_csv(output_path, index=False)
    print(f"Input rows: {len(skill_sets_all):,}")
    print(f"Rows used (contain {source_skill!r} token): {len(skill_sets):,}")
    print(f"Rows dropped (didn't contain token): {dropped:,}")
    print(f"Unique skills in cohort: {len(skills):,}")
    print(f"Output rows (neighbors): {len(out):,}")
    print(f"Wrote: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

