import argparse
import re
from pathlib import Path

import pandas as pd


def compile_patterns(keywords: list[str]) -> list[re.Pattern]:
    patterns: list[re.Pattern] = []
    for keyword in keywords:
        keyword = str(keyword)
        if any(char in keyword for char in ["(", ")", "[", "]", "+", "*", "?", "^", "$", "|", "\\"]):
            pattern_str = keyword
        else:
            pattern_str = r"\b" + re.escape(keyword) + r"\b"
        try:
            patterns.append(re.compile(pattern_str, re.IGNORECASE))
        except re.error:
            patterns.append(re.compile(r"\b" + re.escape(keyword) + r"\b", re.IGNORECASE))
    return patterns


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Order test using singlelib.csv (tag filter 1). Adds a new column to the input file "
            "without overwriting existing extraction columns."
        )
    )
    parser.add_argument(
        "--input",
        default="Final_stage_1_old_and_new /single_filtered_matched.csv",
        help="Input CSV with jobdescription column (default: Final_stage_1_old_and_new /single_filtered_matched.csv)",
    )
    parser.add_argument(
        "--lib",
        default="singlelib.csv",
        help="Library CSV with tag filter 1 (default: singlelib.csv)",
    )
    parser.add_argument(
        "--output",
        default="Final_stage_1_old_and_new /single_filtered_matched_order_test.csv",
        help="Output CSV path (default: Final_stage_1_old_and_new /single_filtered_matched_order_test.csv)",
    )
    parser.add_argument(
        "--column",
        default="match_order_test",
        help="Name of the new extraction column (default: match_order_test)",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    lib_path = Path(args.lib)
    output_path = Path(args.output)

    df = pd.read_csv(input_path)
    if "jobdescription" not in df.columns:
        raise SystemExit(f"Input file {input_path} must contain a 'jobdescription' column.")

    lib = pd.read_csv(lib_path)
    lib.columns = lib.columns.str.lower()
    if "tag filter 1" not in lib.columns:
        raise SystemExit(f"Library file {lib_path} must contain 'tag filter 1' column.")

    keywords = lib["tag filter 1"].dropna().astype(str).str.lower().tolist()
    patterns = compile_patterns(keywords)

    text_series = df["jobdescription"].fillna("").astype(str).str.lower()

    matches = []
    for text in text_series:
        row_matches: list[str] = []
        for keyword, pattern in zip(keywords, patterns, strict=True):
            count = len(pattern.findall(text))
            if count:
                row_matches.extend([keyword] * count)
        matches.append(",".join(row_matches))

    df[args.column] = matches
    df.to_csv(output_path, index=False)
    print(f"Wrote {output_path} with new column: {args.column}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
