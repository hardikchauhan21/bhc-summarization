#!/usr/bin/env python3
"""Blinded clinician evaluation and checklist validation (review points 2, 3, 6, 16).

Sub-commands
------------
export-summaries   Build one Excel workbook per rater for a stratified subset of
                   cases (default 50). Each case shows the source note and every
                   model's summary under a blinded, per-case shuffled label
                   (Summary A/B/C...). The un-blinding key is written to a
                   separate file that the raters must not see.
                   Sheet "Ratings": 1-5 scores for factual correctness,
                   completeness, conciseness, coherence and usefulness as a
                   draft BHC, plus "contains a potentially harmful error".
                   Sheet "Errors": one row per error, with an error type from
                   the taxonomy below and a severity (minor / moderate /
                   potentially harmful).

export-checklist   Write the Phase 1 expected-fact checklist as a CSV for a
                   clinician to validate: is the fact valid, its importance
                   (critical / important / optional), the correct category,
                   extra synonyms, and whether negation handling is right.
                   stats.py --fact-weights uses the returned file to give
                   importance-weighted coverage.

analyze            Read the completed rater workbooks + key and report, per model:
                   mean ratings, % summaries with a potentially harmful error,
                   error counts per type, and the SEVERITY-WEIGHTED ERROR BURDEN
                   (minor = 1, moderate = 3, potentially harmful = 5 per error,
                   per summary). Inter-rater agreement: Cohen's kappa
                   (quadratic-weighted for 1-5 ratings) per item and per error
                   type, plus raw agreement. Paired model comparisons use
                   stats.paired (bootstrap CI, Wilcoxon, effect sizes).

The error taxonomy follows the reviewer's list (point 2) with the
severity scheme of point 16.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

ERROR_TYPES = [
    "unsupported_addition_hallucination",
    "omission",
    "incorrect_medication",
    "incorrect_dose",
    "omitted_allergy",
    "incorrect_diagnosis",
    "negation_polarity_error",
    "temporal_error",
    "incorrect_followup_or_management",
    "incorrect_pending_investigation",
    "contradiction",
    "other",
]
SEVERITIES = {"minor": 1, "moderate": 3, "potentially_harmful": 5}
RATING_ITEMS = ["factual_correctness", "completeness", "conciseness", "coherence", "usefulness_as_draft"]
LABELS = "ABCDEFGH"

INSTRUCTIONS = """INSTRUCTIONS FOR CLINICAL REVIEWERS

You will see a discharge note (the source) and several machine-generated Brief Hospital
Course (BHC) summaries of it, labelled Summary A, B, C... The labels are shuffled for every
case; do not try to work out which system wrote which summary. Please review independently;
do not discuss cases with the other reviewer until all ratings are complete.

Sheet "Ratings" - one row per summary. Score each item 1 (very poor) to 5 (excellent):
  factual_correctness  every statement is supported by the source
  completeness         all clinically important content of the admission is included
  conciseness          no unnecessary or redundant content
  coherence            reads as a clear, well-ordered clinical paragraph
  usefulness_as_draft  how usable it is as a first draft of the BHC (5 = sign with no edits)
  harmful_error        yes / no: contains at least one error that could plausibly harm the patient

Sheet "Errors" - add one row for EACH error you find. Error types:
  unsupported_addition_hallucination  statement not supported by the source
  omission                            clinically important item missing
  incorrect_medication / incorrect_dose / omitted_allergy
  incorrect_diagnosis                 wrong or unsupported diagnosis
  negation_polarity_error             e.g. "no fever" vs "fever"
  temporal_error                      wrong order, timing or duration
  incorrect_followup_or_management    wrong discharge plan / follow-up
  incorrect_pending_investigation     wrong or missing pending result
  contradiction                       contradicts the source or itself
Severity:
  minor                 stylistic or trivial
  moderate              e.g. omitted procedure detail, incorrect temporal relation
  potentially_harmful   e.g. wrong medication/dose, omitted allergy, incorrect follow-up,
                        incorrect pending investigation, false diagnosis
"""


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def outputs_by_model(paths: list[Path]) -> dict[str, dict[str, dict[str, Any]]]:
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for path in paths:
        payload = load_json(path)
        rows = payload.get("outputs", payload) if isinstance(payload, dict) else payload
        for row in rows:
            out.setdefault(row["model"], {})[str(row["case_id"])] = row
    return out


# ---------------------------------------------------------------------------
# export-summaries
# ---------------------------------------------------------------------------
def stratified_pick(cases: list[dict[str, Any]], n: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    by_stratum: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for case in cases:
        by_stratum[case.get("input_stratum") or "all"].append(case)
    for group in by_stratum.values():
        rng.shuffle(group)
    picked: list[dict[str, Any]] = []
    while len(picked) < n and any(by_stratum.values()):
        for key in sorted(by_stratum):
            if by_stratum[key] and len(picked) < n:
                picked.append(by_stratum[key].pop())
    return picked


def cmd_export_summaries(args: argparse.Namespace) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font
    from openpyxl.worksheet.datavalidation import DataValidation

    payload = load_json(args.cases)
    cases = payload["cases"] if isinstance(payload, dict) else payload
    models = outputs_by_model(args.outputs)
    common = set.intersection(*(set(v) for v in models.values()))
    cases = [c for c in cases if str(c["case_id"]) in common]
    chosen = stratified_pick(cases, args.n, args.seed)
    rng = random.Random(args.seed + 1)

    key_rows = []
    items = []
    for case_number, case in enumerate(chosen, start=1):
        model_ids = sorted(models)
        rng.shuffle(model_ids)
        for label, model in zip(LABELS, model_ids):
            item_id = f"C{case_number:03d}-{label}"
            key_rows.append({"item_id": item_id, "case_id": case["case_id"], "model": model})
            items.append((item_id, case_number, case, label, models[model][str(case["case_id"])]["summary"]))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "UNBLINDING_KEY_do_not_send_to_raters.csv").open("w", newline="", encoding="utf-8") as h:
        writer = csv.DictWriter(h, fieldnames=["item_id", "case_id", "model"])
        writer.writeheader()
        writer.writerows(key_rows)

    for rater in range(1, args.raters + 1):
        wb = Workbook()
        ws = wb.active
        ws.title = "Instructions"
        for line in INSTRUCTIONS.splitlines():
            ws.append([line])
        ws.column_dimensions["A"].width = 110

        cases_ws = wb.create_sheet("Cases")
        cases_ws.append(["case_no", "source_note"])
        for case_number, case in enumerate(chosen, start=1):
            cases_ws.append([case_number, case["source_note"]])
        cases_ws.column_dimensions["B"].width = 140
        for row in cases_ws.iter_rows(min_row=2):
            row[1].alignment = Alignment(wrap_text=True, vertical="top")

        rate = wb.create_sheet("Ratings")
        header = ["item_id", "case_no", "summary_label", "summary"] + RATING_ITEMS + ["harmful_error", "comments"]
        rate.append(header)
        for item_id, case_number, _, label, summary in items:
            rate.append([item_id, case_number, f"Summary {label}", summary] + [None] * (len(RATING_ITEMS) + 2))
        rate.column_dimensions["D"].width = 90
        for row in rate.iter_rows(min_row=2):
            row[3].alignment = Alignment(wrap_text=True, vertical="top")
        for cell in rate[1]:
            cell.font = Font(bold=True)
        last = len(items) + 1
        score_dv = DataValidation(type="whole", operator="between", formula1="1", formula2="5", allow_blank=True)
        yes_no = DataValidation(type="list", formula1='"yes,no"', allow_blank=True)
        rate.add_data_validation(score_dv)
        rate.add_data_validation(yes_no)
        score_dv.add(f"E2:I{last}")
        yes_no.add(f"J2:J{last}")

        errors = wb.create_sheet("Errors")
        errors.append(["item_id", "error_type", "severity", "text_in_summary_or_missing_item", "comment"])
        type_dv = DataValidation(type="list", formula1='"' + ",".join(ERROR_TYPES) + '"', allow_blank=True)
        sev_dv = DataValidation(type="list", formula1='"' + ",".join(SEVERITIES) + '"', allow_blank=True)
        errors.add_data_validation(type_dv)
        errors.add_data_validation(sev_dv)
        type_dv.add("B2:B2000")
        sev_dv.add("C2:C2000")
        errors.column_dimensions["D"].width = 70

        path = args.out_dir / f"rater_{rater}.xlsx"
        wb.save(path)
        print(f"Wrote {path}")
    print(f"{len(chosen)} cases x {len(models)} models = {len(items)} summaries per rater")


# ---------------------------------------------------------------------------
# export-checklist
# ---------------------------------------------------------------------------
def cmd_export_checklist(args: argparse.Namespace) -> None:
    cases = load_json(args.annotated)
    fields = ["case_id", "fact_id", "category", "label", "required_terms", "clinician_valid",
              "clinician_importance", "clinician_category", "extra_synonyms", "negation_handling_ok", "notes"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for case in cases:
            for fact in case["facts"]:
                writer.writerow({
                    "case_id": case["case_id"], "fact_id": fact["id"], "category": fact["category"],
                    "label": fact["label"],
                    "required_terms": " AND ".join("(" + " OR ".join(g) + ")" for g in fact["required_groups"]),
                    "clinician_valid": "", "clinician_importance": "", "clinician_category": "",
                    "extra_synonyms": "", "negation_handling_ok": "", "notes": "",
                })
    print(f"Wrote {args.out}. Ask the clinician to fill: clinician_valid (yes/no), "
          "clinician_importance (critical/important/optional), and the other clinician_* columns.")


# ---------------------------------------------------------------------------
# analyze
# ---------------------------------------------------------------------------
def cohen_kappa(a: list[Any], b: list[Any], weights: str | None = None, categories: list[Any] | None = None) -> float | None:
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if len(pairs) < 2:
        return None
    cats = categories or sorted({x for p in pairs for x in p})
    k = len(cats)
    if k < 2:
        return 1.0
    index = {c: i for i, c in enumerate(cats)}
    observed = [[0.0] * k for _ in range(k)]
    for x, y in pairs:
        observed[index[x]][index[y]] += 1
    n = len(pairs)
    row = [sum(r) / n for r in observed]
    col = [sum(observed[i][j] for i in range(k)) / n for j in range(k)]

    def w(i: int, j: int) -> float:
        if weights == "quadratic":
            return ((i - j) ** 2) / ((k - 1) ** 2)
        return 0.0 if i == j else 1.0

    po = sum(w(i, j) * observed[i][j] / n for i in range(k) for j in range(k))
    pe = sum(w(i, j) * row[i] * col[j] for i in range(k) for j in range(k))
    return round(1 - po / pe, 4) if pe else None


def read_rater(path: Path) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    from openpyxl import load_workbook

    wb = load_workbook(path, data_only=True)
    ratings: dict[str, dict[str, Any]] = {}
    sheet = wb["Ratings"]
    header = [c.value for c in sheet[1]]
    for row in sheet.iter_rows(min_row=2, values_only=True):
        record = dict(zip(header, row))
        if record.get("item_id"):
            ratings[record["item_id"]] = record
    errors = []
    sheet = wb["Errors"]
    header = [c.value for c in sheet[1]]
    for row in sheet.iter_rows(min_row=2, values_only=True):
        record = dict(zip(header, row))
        if record.get("item_id") and record.get("error_type"):
            errors.append(record)
    return ratings, errors


def cmd_analyze(args: argparse.Namespace) -> None:
    from stats import paired, holm

    key = {}
    with args.key.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key[row["item_id"]] = row
    raters = [read_rater(p) for p in args.raters]
    items = sorted(key)

    # Per item, per rater: ratings and weighted error burden.
    per_item: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ratings, errors in raters:
        burden: dict[str, float] = defaultdict(float)
        counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for error in errors:
            burden[error["item_id"]] += SEVERITIES.get(str(error.get("severity") or "minor"), 1)
            counts[error["item_id"]][error["error_type"]] += 1
        for item in items:
            r = ratings.get(item, {})
            per_item[item].append({
                **{k: (int(r[k]) if r.get(k) not in (None, "") else None) for k in RATING_ITEMS},
                "harmful_error": (str(r.get("harmful_error")).lower() == "yes") if r.get("harmful_error") else None,
                "error_burden": burden[item],
                "error_counts": dict(counts[item]),
            })

    # Inter-rater agreement (first two raters; pairwise mean if more).
    agreement: dict[str, Any] = {}
    if len(raters) >= 2:
        pairs = [(i, j) for i in range(len(raters)) for j in range(i + 1, len(raters))]

        def mean_kappa(getter, weights=None, categories=None):
            values = [cohen_kappa([getter(per_item[it][i]) for it in items], [getter(per_item[it][j]) for it in items],
                                  weights, categories) for i, j in pairs]
            values = [v for v in values if v is not None]
            return round(statistics.fmean(values), 4) if values else None

        for item_name in RATING_ITEMS:
            agreement[item_name] = {"quadratic_weighted_kappa": mean_kappa(lambda r, k=item_name: r[k], "quadratic",
                                                                           [1, 2, 3, 4, 5])}
        agreement["harmful_error"] = {"kappa": mean_kappa(lambda r: r["harmful_error"], None, [False, True])}
        for error_type in ERROR_TYPES:
            agreement[f"any_{error_type}"] = {
                "kappa": mean_kappa(lambda r, e=error_type: r["error_counts"].get(e, 0) > 0, None, [False, True])}

    # Per-model summaries, averaging raters per item.
    by_model: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    for item in items:
        model, case_id = key[item]["model"], key[item]["case_id"]
        scores = per_item[item]
        averaged = {}
        for name in RATING_ITEMS + ["error_burden"]:
            values = [s[name] for s in scores if s[name] is not None]
            averaged[name] = statistics.fmean(values) if values else None
        flags = [s["harmful_error"] for s in scores if s["harmful_error"] is not None]
        averaged["harmful_error_any_rater"] = float(any(flags)) if flags else None
        for error_type in ERROR_TYPES:
            averaged[f"n_{error_type}"] = statistics.fmean(s["error_counts"].get(error_type, 0) for s in scores)
        by_model[model][case_id] = averaged

    summary = {}
    for model, cases in by_model.items():
        summary[model] = {"n_summaries": len(cases)}
        for name in RATING_ITEMS + ["error_burden", "harmful_error_any_rater"] + [f"n_{e}" for e in ERROR_TYPES]:
            values = [c[name] for c in cases.values() if c.get(name) is not None]
            summary[model][f"mean_{name}"] = round(statistics.fmean(values), 3) if values else None

    comparisons = []
    for model_a, model_b in args.pair or []:
        a, b = by_model.get(model_a) or by_model.get(f"ollama:{model_a}"), by_model.get(model_b) or by_model.get(f"ollama:{model_b}")
        if not a or not b:
            continue
        ids = sorted(set(a) & set(b))
        res = {}
        for name in RATING_ITEMS + ["error_burden"]:
            pairs_ = [(a[i][name], b[i][name]) for i in ids if a[i][name] is not None and b[i][name] is not None]
            if len(pairs_) >= 5:
                res[name] = paired([x for x, _ in pairs_], [y for _, y in pairs_], 10_000, 42)
        for name, adj in zip(list(res), holm([r["p_wilcoxon"] for r in res.values()])):
            res[name]["p_holm"] = adj
        comparisons.append({"a": model_a, "b": model_b, "metrics": res})

    result = {"n_raters": len(raters), "severity_weights": SEVERITIES, "inter_rater_agreement": agreement,
              "model_summary": summary, "comparisons": comparisons}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("export-summaries")
    p.add_argument("--cases", type=Path, required=True)
    p.add_argument("--outputs", type=Path, nargs="+", required=True, help="One output file per model")
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--raters", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=Path, required=True)
    p = sub.add_parser("export-checklist")
    p.add_argument("--annotated", type=Path, required=True, help="data/processed/annotated_cases.json")
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("analyze")
    p.add_argument("--key", type=Path, required=True)
    p.add_argument("--raters", type=Path, nargs="+", required=True, help="Completed rater_*.xlsx files")
    p.add_argument("--pair", nargs=2, action="append", metavar=("MODEL_A", "MODEL_B"))
    p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    {"export-summaries": cmd_export_summaries, "export-checklist": cmd_export_checklist,
     "analyze": cmd_analyze}[args.command](args)


if __name__ == "__main__":
    main()
