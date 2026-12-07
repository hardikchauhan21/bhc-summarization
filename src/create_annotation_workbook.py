#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


TARGET_SECTIONS = {
    "Diagnosis": ("discharge diagnosis", "discharge diagnoses", "diagnosis"),
    "Medications": ("discharge medications", "medications on discharge", "medication"),
    "Allergies": ("allergies", "allergy"),
    "Pending tests": ("pending results", "pending test", "pending studies"),
    "Follow-up": ("follow up", "follow-up", "followup"),
    "Discharge condition": ("discharge condition", "condition on discharge", "disposition"),
}


def normalise_heading(line: str) -> str:
    return re.sub(r"[^a-z ]", "", line.lower()).strip()


def extract_candidate_sections(note: str) -> dict[str, str]:
    lines = [line.strip() for line in note.splitlines()]
    result: dict[str, str] = {}
    for display_name, candidates in TARGET_SECTIONS.items():
        start = None
        for index, line in enumerate(lines):
            heading = normalise_heading(line)
            if any(candidate in heading for candidate in candidates) and len(line) < 100:
                start = index + 1
                break
        if start is None:
            result[display_name] = "Not found automatically; inspect the full source note."
            continue
        block: list[str] = []
        for line in lines[start : start + 12]:
            if not line:
                if block:
                    break
                continue
            if line.endswith(":") and len(line) < 100:
                break
            block.append(line)
        result[display_name] = " ".join(block) or "Section heading found, but no text was extracted."
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()

    cases: list[dict[str, Any]] = json.loads(args.cases.read_text(encoding="utf-8"))[: args.limit]
    lines = ["# Checklist Annotation Workbook", "", "For each case, turn source facts into atomic facts in the JSON schema used by `data/demo_cases.json`. Do not assign clinical-harm claims; record whether a fact belongs in the fixed discharge checklist.", ""]
    for case in cases:
        lines.extend([f"## {case['case_id']}", ""])
        for section, content in extract_candidate_sections(case["source_note"]).items():
            lines.extend([f"### {section}", content, ""])
        lines.extend(["### Checklist facts to add", "", "- [ ] Fact text:", "  - Category:", "  - Required terms / acceptable paraphrases:", "", "---", ""])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote review workbook for {len(cases)} cases to {args.output}")


if __name__ == "__main__":
    main()
