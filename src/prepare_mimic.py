#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path
from typing import TextIO


TEXT_COLUMNS = ("text", "note_text", "discharge_summary")


def open_csv(path: Path) -> TextIO:
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", newline="")
    return path.open("r", encoding="utf-8", newline="")


def find_text_column(columns: list[str] | None) -> str:
    if not columns:
        raise ValueError("The CSV has no header row.")
    for column in TEXT_COLUMNS:
        if column in columns:
            return column
    raise ValueError(
        "Could not find a note text column. Expected one of: " + ", ".join(TEXT_COLUMNS)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="MIMIC discharge CSV or CSV.GZ file")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--min-chars", type=int, default=800)
    args = parser.parse_args()

    selected: list[dict[str, str]] = []
    with open_csv(args.input) as handle:
        reader = csv.DictReader(handle)
        text_column = find_text_column(reader.fieldnames)
        for row_number, row in enumerate(reader, start=1):
            text = (row.get(text_column) or "").strip()
            if len(text) < args.min_chars:
                continue
            case_id = row.get("note_id") or row.get("hadm_id") or f"mimic-{row_number}"
            selected.append(
                {
                    "case_id": str(case_id),
                    "source_note": text,
                    "facts": [],
                    "annotation_status": "needs_checklist_annotation",
                }
            )
            if len(selected) >= args.limit:
                break

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(selected, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(selected)} cases in {args.output}")
    print("Next step: create or review the required-fact checklists before running the audit.")


if __name__ == "__main__":
    main()
