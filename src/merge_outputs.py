#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+", help="One JSON list per provider/model")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    merged = []
    seen = set()
    for path in args.inputs:
        records = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(records, list):
            raise ValueError(f"{path} must contain a JSON list.")
        for record in records:
            required = {"case_id", "model", "summary"}
            missing = required - record.keys()
            if missing:
                raise ValueError(f"{path} has a record missing: {sorted(missing)}")
            key = (record["case_id"], record["model"])
            if key in seen:
                raise ValueError(f"Duplicate case/model output: {key}")
            seen.add(key)
            merged.append(record)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
    print(f"Merged {len(merged)} outputs from {len(args.inputs)} file(s) into {args.output}")


if __name__ == "__main__":
    main()
