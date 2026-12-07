#!/usr/bin/env python3
"""Walk audit_report.json's failed facts (plus any you flag manually) and
record an error-type label for each one, next to the source note.

Usage:
    python src/annotate_errors.py \
        --cases data/annotated_cases.json \
        --report results/audit_report.json \
        --out results/error_annotations.json

Resumable: re-run any time, already-annotated (case_id, model, fact_id)
triples are skipped. Ctrl+C at any prompt saves what you've done so far.

Error codes (see the taxonomy doc / earlier discussion):
    OMIT      fact absent from the summary entirely
    VAL       fact present, but a value is wrong (dose, date, duration...)
    NEG       summary states the opposite of the source
    PARA      fact is genuinely present, worded differently than the checklist
              expects -- this is the CHECKER's error, not the model's
    HALL      summary states something not supported by the source at all
    MISPLACE  correct fact, but under the wrong heading/section
    FMT       formatting noise (preamble, missing headings) -- not a factual
              error, but worth tracking separately
    TERM      fact present and correct, but stated in imprecise/non-clinical
              language where the source used a precise term (or vice versa)
    CONTRA    the summary states two conflicting things about the same fact
              in different sections (e.g. different doses in two places)
    OK        on review, the checker's "absent" was actually a bug -- treat
              as present (lets you correct the record without editing JSON)
    SKIP      not sure / revisit later
"""

from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path
from typing import Any

CODES = ["OMIT", "VAL", "NEG", "PARA", "HALL", "MISPLACE", "FMT", "TERM", "CONTRA", "OK", "SKIP"]

CODE_HELP = """
  OMIT      fact absent entirely
  VAL       present, wrong value (dose/date/duration/etc.)
  NEG       summary states the opposite of the source
  PARA      genuinely present, checker missed the wording
  HALL      summary states something the source doesn't support
  MISPLACE  correct fact, wrong section/heading
  FMT       formatting noise, not a factual error
  TERM      present and correct, but imprecise/wrong-register wording
  CONTRA    summary contradicts itself about this fact across sections
  OK        checker was wrong -- this fact IS present, no error
  SKIP      revisit later
""".strip("\n")


def load(path: Path) -> Any:
    return json.loads(path.read_text())


def save(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n")


def wrap(text: str, width: int = 100) -> str:
    return "\n".join(textwrap.wrap(text, width=width)) or text


def find_note_excerpt(note: str, terms: list[str], window: int = 300) -> str:
    """Best-effort: show the bit of the source note most likely relevant,
    by finding the first checklist term that appears in it."""
    lowered = note.lower()
    for term in terms:
        term_clean = term.rstrip("*").lower()
        idx = lowered.find(term_clean)
        if idx != -1:
            start = max(0, idx - window // 2)
            end = min(len(note), idx + window // 2)
            return ("... " if start > 0 else "") + note[start:end].strip() + (" ..." if end < len(note) else "")
    return note[:window].strip() + (" ..." if len(note) > window else "")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True, help="audit_report.json from audit.py")
    parser.add_argument("--out", type=Path, default=Path("results/error_annotations.json"))
    parser.add_argument("--include-present", action="store_true",
                         help="also let you flag facts marked PRESENT (to catch false positives / HALL)")
    args = parser.parse_args()

    cases = {c["case_id"]: c for c in load(args.cases)}
    report = load(args.report)
    facts_by_id = {
        (case_id, fact["id"]): fact
        for case_id, case in cases.items()
        for fact in case["facts"]
    }

    existing: list[dict[str, Any]] = load(args.out) if args.out.exists() else []
    done = {(a["case_id"], a["model"], a["fact_id"]) for a in existing}

    queue = []
    for item in report["per_output"]:
        for check in item["checks"]:
            if not args.include_present and check["present"]:
                continue
            key = (item["case_id"], item["model"], check["fact_id"])
            if key in done:
                continue
            queue.append((item, check))

    print(f"{len(queue)} facts to review ({len(done)} already annotated).")
    if not queue:
        print("Nothing to do.")
        return
    print(CODE_HELP, "\n")

    try:
        for i, (item, check) in enumerate(queue, 1):
            case = cases[item["case_id"]]
            fact = facts_by_id[(item["case_id"], check["fact_id"])]
            print("=" * 100)
            print(f"[{i}/{len(queue)}]  case={item['case_id']}  model={item['model']}  "
                  f"fact={check['fact_id']}  category={check['category']}  "
                  f"checker_says={'PRESENT' if check['present'] else 'ABSENT'}")
            print(f"-- fact: {fact['label']}")
            terms = [t for group in fact["required_groups"] for t in group]
            print(f"-- checklist terms: {terms}")
            print("-- source note excerpt:")
            print(wrap(find_note_excerpt(case["source_note"], terms)))
            print("-- model summary:")
            print(wrap(item["summary"]))
            while True:
                code = input(f"\nerror type [{'/'.join(CODES)}] (blank=SKIP, q=quit): ").strip().upper() or "SKIP"
                if code == "Q":
                    raise KeyboardInterrupt
                if code in CODES:
                    break
                print(f"  not a valid code, choose from: {', '.join(CODES)}")
            note = "" if code in ("OK", "SKIP") else input("optional note: ").strip()
            existing.append({
                "case_id": item["case_id"],
                "model": item["model"],
                "fact_id": check["fact_id"],
                "category": check["category"],
                "checker_present": check["present"],
                "error_type": code,
                "note": note,
            })
            if i % 5 == 0:
                save(args.out, existing)
    except KeyboardInterrupt:
        print("\nInterrupted -- saving progress...")
    finally:
        save(args.out, existing)
        print(f"Saved {len(existing)} annotations to {args.out}")


if __name__ == "__main__":
    main()
