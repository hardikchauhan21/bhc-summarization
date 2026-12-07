#!/usr/bin/env python3
"""Create reproducible BHC benchmark samples from MIMIC-IV-Ext-BHC.

Changes from the submitted version (review points 4, 5, 9, 10, 13):
  * --n-cases can be 500-1,000+. The shuffle is unchanged (seed 42, same
    eligibility rule), so the first 100 cases of a larger sample are exactly
    the 100 cases used in the paper: the new sample is a superset.
  * Every case gets an input-length stratum (short / medium / long, tertile
    cut-points of the eligible pool) for stratified reporting.
  * --long-output writes a separate sample of the cases EXCLUDED because the
    input was > --max-input-tokens, to be run with the hierarchical strategy.
  * An input-length -> reference-length regression is fitted on eligible
    cases OUTSIDE the evaluation sample, for the adaptive length condition.
  * --few-shot-output writes worked examples drawn from outside the sample.

The output JSON format is backwards compatible with the old scripts.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import statistics
from pathlib import Path

WORD_RE = re.compile(r"\b[\w'-]+\b")


def word_count(text: str) -> int:
    return len(WORD_RE.findall(text))


def fit_line(xs: list[float], ys: list[float]) -> dict[str, float]:
    """Ordinary least squares y = a + b x, plus residual SD."""
    mean_x, mean_y = statistics.fmean(xs), statistics.fmean(ys)
    sxx = sum((x - mean_x) ** 2 for x in xs)
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    slope = sxy / sxx if sxx else 0.0
    intercept = mean_y - slope * mean_x
    residuals = [y - (intercept + slope * x) for x, y in zip(xs, ys)]
    return {"intercept": intercept, "slope": slope,
            "residual_sd": statistics.pstdev(residuals), "n": len(xs)}


def tertile_cuts(values: list[int]) -> tuple[float, float]:
    q = statistics.quantiles(values, n=3)
    return q[0], q[1]


def stratum(value: int, cuts: tuple[float, float]) -> str:
    return "short" if value <= cuts[0] else ("medium" if value <= cuts[1] else "long")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True, help="mimic-iv-bhc.csv")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-cases", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-input-tokens", type=int, default=6500)
    parser.add_argument("--max-target-tokens", type=int, default=900)
    parser.add_argument("--long-output", type=Path, help="Also sample over-length inputs to this file")
    parser.add_argument("--n-long", type=int, default=100)
    parser.add_argument("--few-shot-output", type=Path, help="Write few-shot examples to this file")
    parser.add_argument("--n-few-shot", type=int, default=2)
    args = parser.parse_args()
    if args.n_cases <= 0:
        parser.error("--n-cases must be positive")

    csv.field_size_limit(20_000_000)
    eligible: list[dict[str, object]] = []
    too_long_input: list[dict[str, object]] = []
    excluded = {"input_too_long": 0, "target_too_long_only": 0}
    total = 0
    with args.input.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"note_id", "input", "target", "input_tokens", "target_tokens"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"Expected BHC fields {sorted(required)}; found {reader.fieldnames}")
        for row in reader:
            total += 1
            input_tokens = int(row["input_tokens"])
            target_tokens = int(row["target_tokens"])
            record = {
                "case_id": row["note_id"],
                "source_note": row["input"].strip(),
                "reference_summary": row["target"].strip(),
                "input_tokens": input_tokens,
                "target_tokens": target_tokens,
            }
            if input_tokens > args.max_input_tokens:
                excluded["input_too_long"] += 1
                if target_tokens <= args.max_target_tokens:
                    too_long_input.append(record)
                continue
            if target_tokens > args.max_target_tokens:
                excluded["target_too_long_only"] += 1
                continue
            eligible.append(record)
    if len(eligible) < args.n_cases:
        raise ValueError(f"Only {len(eligible)} eligible cases, requested {args.n_cases}.")

    # IDENTICAL to the submitted version: same order, same RNG, same seed.
    random.Random(args.seed).shuffle(eligible)
    sample = eligible[: args.n_cases]
    outside = eligible[args.n_cases:]

    cuts = tertile_cuts([int(c["input_tokens"]) for c in eligible])
    for case in sample:
        case["input_stratum"] = stratum(int(case["input_tokens"]), cuts)
        case["reference_words"] = word_count(str(case["reference_summary"]))
    for rank, case in enumerate(sample):
        case["sample_rank"] = rank  # rank < 100 == original paper sample

    # Adaptive-length model: fitted only on cases the models are not scored on.
    fit_pool = outside[:20000]
    length_model = fit_line([float(c["input_tokens"]) for c in fit_pool],
                            [float(word_count(str(c["reference_summary"]))) for c in fit_pool])

    payload = {
        "dataset": "MIMIC-IV-Ext-BHC v1.2.0",
        "sampling": {
            "seed": args.seed, "n_cases": args.n_cases, "total_records": total,
            "eligible_cases": len(eligible), "max_input_tokens": args.max_input_tokens,
            "max_target_tokens": args.max_target_tokens, "excluded": excluded,
            "input_token_tertile_cuts": list(cuts),
            "original_paper_subset": "cases with sample_rank < 100",
        },
        "adaptive_length_model": {
            **length_model,
            "description": "reference_words ~ intercept + slope * input_tokens, fitted on "
                           "eligible cases outside the evaluation sample",
        },
        "cases": sample,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.n_cases} cases from {len(eligible)} eligible BHC records to {args.output}")
    print(f"Excluded: {excluded} of {total} records")

    if args.long_output:
        rng = random.Random(args.seed + 1)
        rng.shuffle(too_long_input)
        long_sample = too_long_input[: args.n_long]
        for rank, case in enumerate(long_sample):
            case["input_stratum"] = "over_limit"
            case["reference_words"] = word_count(str(case["reference_summary"]))
            case["sample_rank"] = rank
        long_payload = {**payload, "cases": long_sample,
                        "sampling": {**payload["sampling"], "n_cases": len(long_sample),
                                     "selection": f"input_tokens > {args.max_input_tokens}, seed {args.seed + 1}",
                                     "pool_size": len(too_long_input)}}
        args.long_output.parent.mkdir(parents=True, exist_ok=True)
        args.long_output.write_text(json.dumps(long_payload, indent=2) + "\n", encoding="utf-8")
        print(f"Saved {len(long_sample)} over-length cases to {args.long_output}")

    if args.few_shot_output:
        # Short, typical examples from outside the sample so prompts fit in context.
        pool = [c for c in outside if int(c["input_tokens"]) <= 1200 and 80 <= int(c["target_tokens"]) <= 250]
        examples = pool[: args.n_few_shot]
        if len(examples) < args.n_few_shot:
            print(f"WARNING: only {len(examples)} suitable few-shot examples found.")
        args.few_shot_output.parent.mkdir(parents=True, exist_ok=True)
        args.few_shot_output.write_text(json.dumps({"examples": examples}, indent=2) + "\n", encoding="utf-8")
        print(f"Saved {len(examples)} few-shot examples to {args.few_shot_output}")


if __name__ == "__main__":
    main()
