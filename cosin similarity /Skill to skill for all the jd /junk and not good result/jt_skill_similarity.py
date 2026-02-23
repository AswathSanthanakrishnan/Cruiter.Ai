#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import heapq
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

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


def _write_rows(path: Path, header: list[str], rows: Iterable[list[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Compute Job Title ↔ Skill similarity (binary co-occurrence + cosine) from JD-level data."
        )
    )
    parser.add_argument(
        "--input",
        default="Final_stage_1_old_and_new /single_filtered_matched.csv",
        help="Path to extracted JD dataset CSV (must contain jobtitle and skills column).",
    )
    parser.add_argument(
        "--jobtitle-col",
        default="jobtitle",
        help="Column name for job title.",
    )
    parser.add_argument(
        "--skills-col",
        default="Match 1",
        help="Column name for comma-separated normalized skill tokens.",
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
        help="Return top-k neighbors per source based on cosine similarity.",
    )
    parser.add_argument(
        "--min-df-jt",
        type=int,
        default=1,
        help="Only include job titles with at least this many JDs (df_jt).",
    )
    parser.add_argument(
        "--min-cooccurrence",
        type=int,
        default=1,
        help="Only include JT-skill pairs with at least this cooccurrence count.",
    )
    parser.add_argument(
        "--jt-to-skill-output",
        default="cosin similarity /Skill to skill for all the jd /jt_to_skill_top50_by_similarity.csv",
        help="Output CSV path for jobtitle → skill neighbors.",
    )
    parser.add_argument(
        "--skill-to-jt-output",
        default="cosin similarity /Skill to skill for all the jd /skill_to_jt_top50_by_similarity.csv",
        help="Output CSV path for skill → jobtitle neighbors.",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        raise SystemExit(f"Input file not found: {input_path}")

    top_k: int = args.top_k
    if top_k <= 0:
        raise SystemExit("--top-k must be > 0")
    if args.min_df_jt <= 0:
        raise SystemExit("--min-df-jt must be > 0")
    if args.min_cooccurrence <= 0:
        raise SystemExit("--min-cooccurrence must be > 0")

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

    # JT -> Skill (top-k by cosine similarity, tie-break by cooccurrence)
    jt_rows: list[list[object]] = []
    for jt, skills_counter in jt_skill_cooc.items():
        jt_df = df_jt[jt]
        if jt_df < args.min_df_jt:
            continue
        scored: list[tuple[float, int, str]] = []
        for skill, cooc in skills_counter.items():
            if cooc < args.min_cooccurrence:
                continue
            skill_df = df_skill.get(skill, 0)
            if not skill_df:
                continue
            sim = cooc / math.sqrt(jt_df * skill_df)
            scored.append((sim, cooc, skill))
        scored.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
        for sim, cooc, skill in scored[:top_k]:
            jt_rows.append([jt, skill, cooc, f"{sim:.12f}"])

    _write_rows(
        Path(args.jt_to_skill_output),
        header=["jobtitle", "skill", "cooccurrence", "similarity"],
        rows=jt_rows,
    )

    # Skill -> JT: keep top-k job titles per skill without storing full inversion.
    skill_heaps: dict[str, list[tuple[float, int, str]]] = {s: [] for s in df_skill.keys()}

    for jt, skills_counter in jt_skill_cooc.items():
        jt_df = df_jt[jt]
        if jt_df < args.min_df_jt:
            continue
        for skill, cooc in skills_counter.items():
            if cooc < args.min_cooccurrence:
                continue
            skill_df = df_skill.get(skill, 0)
            if not skill_df:
                continue
            sim = cooc / math.sqrt(jt_df * skill_df)
            heap = skill_heaps.setdefault(skill, [])
            item = (sim, cooc, jt)
            if len(heap) < top_k:
                heapq.heappush(heap, item)
            elif item > heap[0]:
                heapq.heapreplace(heap, item)

    skill_rows: list[list[object]] = []
    for skill, heap in skill_heaps.items():
        if not heap:
            continue
        heap_sorted = sorted(heap, reverse=True)
        for sim, cooc, jt in heap_sorted:
            skill_rows.append([skill, jt, cooc, f"{sim:.12f}"])

    _write_rows(
        Path(args.skill_to_jt_output),
        header=["skill", "jobtitle", "cooccurrence", "similarity"],
        rows=skill_rows,
    )

    print(f"Input: {input_path}")
    print(f"Job titles: {len(df_jt)} | Skills: {len(df_skill)}")
    print(f"Filters: min_df_jt={args.min_df_jt} | min_cooccurrence={args.min_cooccurrence} | top_k={top_k}")
    print(f"JT→Skill rows written: {len(jt_rows)} -> {args.jt_to_skill_output}")
    print(f"Skill→JT rows written: {len(skill_rows)} -> {args.skill_to_jt_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
