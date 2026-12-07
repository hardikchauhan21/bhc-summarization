#!/usr/bin/env python3
"""Rule-based baseline for auditing discharge-summary information retention."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from matching import fact_is_present


def evaluate_case(case: dict[str, Any], summary: str, section_aware: bool = False) -> list[dict[str, Any]]:
    return [
        {
            "fact_id": fact["id"],
            "category": fact["category"],
            "label": fact["label"],
            "present": fact_is_present(summary, fact, section_aware),
        }
        for fact in case["facts"]
    ]


def percentage(numerator: int, denominator: int) -> float:
    return round(100 * numerator / denominator, 1) if denominator else 0.0


def build_report(cases: list[dict[str, Any]], outputs: list[dict[str, Any]], section_aware: bool = False) -> dict[str, Any]:
    cases_by_id = {case["case_id"]: case for case in cases}
    per_output: list[dict[str, Any]] = []

    for output in outputs:
        case = cases_by_id.get(output["case_id"])
        if case is None:
            raise ValueError(f"Unknown case_id in model outputs: {output['case_id']}")
        checks = evaluate_case(case, output["summary"], section_aware)
        per_output.append({**output, "checks": checks})

    aggregated: dict[str, dict[str, Any]] = {}
    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in per_output:
        by_model[item["model"]].append(item)

    for model, model_outputs in by_model.items():
        categories: dict[str, dict[str, int]] = defaultdict(lambda: {"present": 0, "total": 0})
        for item in model_outputs:
            for check in item["checks"]:
                bucket = categories[check["category"]]
                bucket["total"] += 1
                bucket["present"] += int(check["present"])

        category_scores = {
            category: percentage(values["present"], values["total"])
            for category, values in sorted(categories.items())
        }
        total_present = sum(values["present"] for values in categories.values())
        total_facts = sum(values["total"] for values in categories.values())
        aggregated[model] = {
            "overall_information_coverage": percentage(total_present, total_facts),
            "category_scores": category_scores,
        }

    return {"per_output": per_output, "model_scores": aggregated}


def leaderboard_markdown(report: dict[str, Any]) -> str:
    all_categories = sorted(
        {
            category
            for result in report["model_scores"].values()
            for category in result["category_scores"]
        }
    )
    headers = ["Model", "Overall coverage"] + [category.replace("_", " ") for category in all_categories]
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]

    ranked_models = sorted(
        report["model_scores"].items(),
        key=lambda pair: pair[1]["overall_information_coverage"],
        reverse=True,
    )
    for model, result in ranked_models:
        scores = result["category_scores"]
        cells = [model, f"{result['overall_information_coverage']:.1f}%"]
        cells.extend(f"{scores.get(category, 0.0):.1f}%" for category in all_categories)
        lines.append("| " + " | ".join(cells) + " |")

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "This prototype measures checklist coverage. It does not yet identify paraphrases, negation errors, temporal errors, or hallucinations.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--outputs", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--section-aware", action="store_true", help="search each fact only in its own summary section")
    args = parser.parse_args()

    cases = json.loads(args.cases.read_text())
    outputs = json.loads(args.outputs.read_text())
    report = build_report(cases, outputs, args.section_aware)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "audit_report.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.out_dir / "leaderboard.md").write_text(leaderboard_markdown(report))
    print(leaderboard_markdown(report))
    print(f"Saved results to {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
