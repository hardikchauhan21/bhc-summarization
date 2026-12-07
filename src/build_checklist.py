#!/usr/bin/env python3
"""Interactively build annotated_cases.json by hand, fast.

This is NOT auto-annotation. No model reads your notes or decides what a
fact is -- you do, for every case. This tool only removes the busywork of
hand-typing JSON: it shows you the note's likely sections (same regex
extraction as create_annotation_workbook.py) and lets you enter each fact
as one short line of terms instead of a JSON object. It assembles the
schema for you.

For each case, for each category, you type zero or more facts as:

    label | term1, term2 | term3

  - everything before the first "|" is the fact's label
  - each "|"-separated group after that is one required_groups entry
  - commas inside a group separate acceptable alternative terms
  - a term ending in "*" is a suffix match (e.g. "allerg*")
  - blank line finishes that category; typing "skip" skips the category
    entirely; typing "q" saves and quits immediately

Example input for an allergy fact:
    Penicillin allergy | penicillin | allerg*
  -> {"label": "Penicillin allergy",
      "required_groups": [["penicillin"], ["allerg*"]]}

Resumable: re-run any time, cases already in --output are skipped.

Usage:
    python src/build_checklist.py \
        --cases data/processed/mimic_cases.json \
        --output data/processed/annotated_cases.json \
        --limit 100
"""

from __future__ import annotations

import argparse
import json
import re
import textwrap
from pathlib import Path
from typing import Any

# Reuse the exact same section-finding regex as create_annotation_workbook.py,
# so what you see here is what that workbook would have shown you.
TARGET_SECTIONS = {
    "diagnosis": ("discharge diagnosis", "discharge diagnoses", "diagnosis"),
    "medication": ("discharge medications", "medications on discharge", "medication"),
    "allergy": ("allergies", "allergy"),
    "pending_test": ("pending results", "pending test", "pending studies"),
    "follow_up": ("follow up", "follow-up", "followup"),
    "discharge_condition": ("discharge condition", "condition on discharge", "disposition"),
}
CATEGORY_LABELS = {
    "diagnosis": "Diagnosis",
    "medication": "Medications",
    "allergy": "Allergies",
    "pending_test": "Pending tests",
    "follow_up": "Follow-up",
    "discharge_condition": "Discharge condition",
}


def normalise_heading(line: str) -> str:
    return re.sub(r"[^a-z ]", "", line.lower()).strip()


def extract_candidate_sections(note: str) -> dict[str, str]:
    lines = [line.strip() for line in note.splitlines()]
    result: dict[str, str] = {}
    for key, candidates in TARGET_SECTIONS.items():
        start = None
        for index, line in enumerate(lines):
            heading = normalise_heading(line)
            if any(candidate in heading for candidate in candidates) and len(line) < 100:
                start = index + 1
                break
        if start is None:
            result[key] = ""
            continue
        block: list[str] = []
        for line in lines[start:start + 12]:
            if not line:
                if block:
                    break
                continue
            if line.endswith(":") and len(line) < 100:
                break
            block.append(line)
        result[key] = " ".join(block)


    return result


def wrap(text: str, width: int = 100) -> str:
    return "\n".join(textwrap.wrap(text, width=width)) or "(nothing auto-extracted -- check the note yourself)"


def parse_fact_line(line: str, fact_number: int, category: str) -> dict[str, Any] | None:
    parts = [p.strip() for p in line.split("|")]
    if not parts or not parts[0]:
        return None
    label = parts[0]
    groups: list[list[str]] = []
    for group_text in parts[1:]:
        terms = [t.strip() for t in group_text.split(",") if t.strip()]
        if terms:
            groups.append(terms)
    if not groups:
        print(f"  (skipped -- no terms given after the label for '{label}')")
        return None
    fact_id = f"{category}_{fact_number}"
    return {"id": fact_id, "category": category, "label": label, "required_groups": groups}


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/processed/annotated_cases.json"))
    parser.add_argument("--limit", type=int, default=0, help="0 means all input cases")
    args = parser.parse_args()

    cases: list[dict[str, Any]] = load(args.cases)
    chosen = cases[: args.limit] if args.limit else cases

    results: list[dict[str, Any]] = load(args.output) if args.output.exists() else []
    done_ids = {c["case_id"] for c in results}

    remaining = [c for c in chosen if c["case_id"] not in done_ids]
    print(f"{len(remaining)} cases to annotate ({len(done_ids)} already done).")
    print(__doc__.split("Usage:")[0])

    try:
        for number, case in enumerate(remaining, start=1):
            print("=" * 100)
            print(f"[{number}/{len(remaining)}]  case_id = {case['case_id']}")
            sections = extract_candidate_sections(case["source_note"])
            facts: list[dict[str, Any]] = []

            for category, heading in CATEGORY_LABELS.items():
                print(f"\n-- {heading} (auto-extracted, verify against the full note if unsure) --")
                print(wrap(sections.get(category, "")))
                fact_number = 1
                while True:
                    line = input(f"  [{category}] fact (label | terms | terms...), blank=next section, "
                                 f"'skip'=skip section, 'q'=save & quit: ").strip()
                    if line.lower() == "q":
                        raise KeyboardInterrupt
                    if line.lower() == "skip" or line == "":
                        break
                    fact = parse_fact_line(line, fact_number, category)
                    if fact:
                        facts.append(fact)
                        fact_number += 1

            results.append({
                "case_id": case["case_id"],
                "source_note": case["source_note"],
                "annotation_status": "annotated",
                "facts": facts,
            })
            print(f"  -> {len(facts)} fact(s) recorded for this case.")
            if number % 3 == 0:
                save(args.output, results)
    except KeyboardInterrupt:
        print("\nStopping -- saving progress...")
    finally:
        save(args.output, results)
        print(f"Saved {len(results)} annotated cases to {args.output}")


if __name__ == "__main__":
    main()
