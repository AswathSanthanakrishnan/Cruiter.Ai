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
    tokens = [t.strip().lower() for t in str(cell).split(',')]
    return {t for t in tokens if t}


def _normalize_title(title: str) -> str:
    if title is None:
        return ''
    normalized = str(title).strip().lower()
    normalized = ' '.join(normalized.split())
    return normalized


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            'Compute source_skill -> job titles using co-occurrence and TF-IDF weighted cosine similarity '
            'across the full extracted dataset.'
        )
    )
    parser.add_argument(
        '--input',
        default='Final_stage_1_old_and_new /single_filtered_matched.csv',
        help='Input extracted CSV (default: Final_stage_1_old_and_new /single_filtered_matched.csv)',
    )
    parser.add_argument(
        '--title-column',
        default='jobtitle',
        help='Job title column name (default: jobtitle)',
    )
    parser.add_argument(
        '--description-column',
        default='jobdescription',
        help='Job description column name (used for dedupe; default: jobdescription)',
    )
    parser.add_argument(
        '--match-column',
        default='Match 1',
        help='Extracted match column name (default: Match 1)',
    )
    parser.add_argument(
        '--source-skill',
        default='java',
        help='Anchor/source skill token (default: java)',
    )
    parser.add_argument(
        '--dedupe',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='Drop duplicate rows by (title, description) before computing (default: True).',
    )
    parser.add_argument(
        '--min-cooccurrence',
        type=int,
        default=1,
        help='Minimum # of JDs that contain both title and source skill (default: 1).',
    )
    parser.add_argument(
        '--output',
        default='cosin similarity /java_to_jobtitle_similarity_full.csv',
        help='Output CSV (default: cosin similarity /java_to_jobtitle_similarity_full.csv)',
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    source_skill = str(args.source_skill).strip().lower()

    usecols = [args.title_column, args.match_column]
    if args.dedupe:
        usecols.append(args.description_column)

    df = pd.read_csv(input_path, usecols=usecols, keep_default_na=False)

    if args.dedupe:
        df = df.drop_duplicates(subset=[args.title_column, args.description_column]).copy()

    titles = df[args.title_column].map(_normalize_title)
    matches = df[args.match_column]

    token_sets: list[set[str]] = []
    kept_rows = 0
    for title, match_cell in zip(titles, matches):
        if not title:
            continue
        tokens = _parse_match_cell(match_cell)
        tokens.add(f'jt:{title}')
        token_sets.append(tokens)
        kept_rows += 1

    if not token_sets:
        raise SystemExit('No rows with non-empty job titles to process.')

    mlb = MultiLabelBinarizer(sparse_output=True)
    x_bin = mlb.fit_transform(token_sets)  # docs x terms
    terms = list(mlb.classes_)

    if source_skill not in terms:
        raise SystemExit(
            'Source skill not found in vocabulary: ' + source_skill + '. '
            'Check that it appears in the extracted Match column.'
        )

    source_idx = terms.index(source_skill)

    title_mask = np.array([t.startswith('jt:') for t in terms], dtype=bool)
    title_indices = np.where(title_mask)[0]

    # Co-occurrence: number of docs that contain both source skill and the title token.
    x_source_bin = x_bin[:, source_idx]
    cooc_all = (x_source_bin.T @ x_bin).toarray().ravel().astype(int)

    # TF-IDF weighted cosine similarity between term columns.
    tfidf = TfidfTransformer(norm='l2', use_idf=True, smooth_idf=True)
    x_tfidf = tfidf.fit_transform(x_bin)

    x_source = x_tfidf[:, source_idx]
    dots = (x_source.T @ x_tfidf).toarray().ravel()

    col_norms = np.sqrt(x_tfidf.multiply(x_tfidf).sum(axis=0)).A1
    denom = col_norms[source_idx] * col_norms
    sim_all = np.zeros_like(dots, dtype=float)
    nonzero = denom > 0
    sim_all[nonzero] = dots[nonzero] / denom[nonzero]

    # Basic counts (doc frequency) for each term.
    term_counts = np.asarray(x_bin.sum(axis=0)).ravel().astype(int)
    java_count = int(term_counts[source_idx])

    out = pd.DataFrame(
        {
            'source_skill': source_skill,
            'similar_jobtitle': [terms[i][3:] for i in title_indices],
            'similarity': sim_all[title_indices],
            'cooccurrence': cooc_all[title_indices],
            'title_count': term_counts[title_indices],
            'java_count': java_count,
        }
    )

    out = out[out['cooccurrence'] >= int(args.min_cooccurrence)].copy()
    out = out.sort_values(
        by=['similarity', 'cooccurrence', 'title_count', 'similar_jobtitle'],
        ascending=[False, False, False, True],
    )

    out.to_csv(output_path, index=False)

    print('Input:', input_path)
    print('Rows used:', f'{kept_rows:,}')
    print('Rows containing java:', f'{java_count:,}')
    print('Unique job titles output:', f'{len(out):,}')
    print('Wrote:', output_path)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
