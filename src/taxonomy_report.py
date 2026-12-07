#!/usr/bin/env python3
"""Turn results/error_annotations.json into the taxonomy tables for your report.

Usage:
    python src/taxonomy_report.py --annotations results/error_annotations.json \
        --out results/error_taxonomy.md
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REAL_ERROR_CODES = {"OMIT", "VAL", "NEG", "PARA", "HALL", "MISPLACE", "FMT", "TERM", "CONTRA"}


def load(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text())


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def build_report(annotations: list[dict[str, Any]]) -> str:
    # only count genuine errors in the distribution tables; OK/SKIP are bookkeeping
    errors = [a for a in annotations if a["error_type"] in REAL_ERROR_CODES]
    ok_count = sum(1 for a in annotations if a["error_type"] == "OK")
    skip_count = sum(1 for a in annotations if a["error_type"] == "SKIP")

    models = sorted({a["model"] for a in errors})
    codes = sorted(REAL_ERROR_CODES)

    # Table 1: model x error type, counts and row-normalized %
    by_model: dict[str, Counter] = defaultdict(Counter)
    for a in errors:
        by_model[a["model"]][a["error_type"]] += 1

    rows = []
    for model in models:
        counts = by_model[model]
        total = sum(counts.values()) or 1
        rows.append([model] + [f"{counts[c]} ({100*counts[c]/total:.0f}%)" for c in codes] + [str(total)])
    table1 = md_table(["Model"] + codes + ["Total errors"], rows)

    # Table 2: category x error type (across all models combined)
    by_category: dict[str, Counter] = defaultdict(Counter)
    for a in errors:
        by_category[a["category"]][a["error_type"]] += 1
    categories = sorted(by_category)
    rows2 = []
    for cat in categories:
        counts = by_category[cat]
        total = sum(counts.values())
        rows2.append([cat] + [str(counts[c]) for c in codes] + [str(total)])
    table2 = md_table(["Category"] + codes + ["Total"], rows2)

    # Table 3: per model x category, dominant error type (useful one-liner findings)
    by_model_cat: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for a in errors:
        by_model_cat[(a["model"], a["category"])][a["error_type"]] += 1
    rows3 = []
    for (model, cat), counts in sorted(by_model_cat.items()):
        top_code, top_n = counts.most_common(1)[0]
        rows3.append([model, cat, top_code, str(top_n), str(sum(counts.values()))])
    table3 = md_table(["Model", "Category", "Dominant error", "Count", "Total errors"], rows3)

    lines = [
        "# Error taxonomy report",
        "",
        f"Total facts reviewed: {len(annotations)}  "
        f"(genuine errors: {len(errors)}, checker-was-wrong / OK: {ok_count}, skipped: {skip_count})",
        "",
        "## Error type distribution by model",
        table1,
        "",
        "## Error type distribution by category (all models combined)",
        table2,
        "",
        "## Dominant error type per model x category",
        table3,
        "",
        "## Notes",
        "- OMIT/VAL/NEG/HALL/MISPLACE/FMT/CONTRA are genuine model errors.",
        "- PARA counts are checker weaknesses (fact was actually present, worded",
        "  differently than the checklist terms) -- report these separately from",
        "  model error rates, they measure your matcher's recall, not the model.",
        "- TERM counts are present-and-correct facts stated imprecisely -- a",
        "  precision/register signal, not a coverage miss.",
        "- OK entries mean the automatic checker's ABSENT verdict was itself wrong;",
        "  if that count is large, revisit your `required_groups` terms before",
        "  trusting the coverage numbers in the leaderboard.",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results/error_taxonomy.md"))
    args = parser.parse_args()

    annotations = load(args.annotations)
    if not annotations:
        print("No annotations found -- run annotate_errors.py first.")
        return
    report = build_report(annotations)
    args.out.write_text(report + "\n")
    print(report)
    print(f"\nWritten to {args.out}")


if __name__ == "__main__":
    main()
