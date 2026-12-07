"""Create a transparent, reference-based content audit for BHC summaries.

This is intentionally a lexical proxy, not a clinical factuality evaluator. It
compares generated summaries with the clinician-written BHC reference and
reports whether category-marked reference sentences share sufficient content
terms with a generated summary.

Changes from the submitted version:
  * Works for any number of models (Gemma 3 4B, Med42 ...) instead of two
    hard-coded ones, and for any experiment (--run NAME EVAL_JSON OUTPUT...).
  * Stores per-case matched/total counts so stats.py can put bootstrap CIs
    and effect sizes on the coverage differences (review 17).
  * The matching rule and CATEGORY_PATTERNS are UNCHANGED, so the paper's
    Table VII numbers are reproduced exactly. factuality.py `coverage` adds
    the semantic (NLI) version of the same table (review 7).
  * Running with no --run arguments reproduces the original two experiments.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

from bhc_config import model_label

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "for", "from",
    "had", "has", "he", "her", "his", "in", "is", "it", "of", "on", "or",
    "patient", "she", "that", "the", "their", "then", "this", "to", "was",
    "were", "with", "who", "will",
}

# These cues identify broad clinical content categories. A sentence may belong
# to more than one category; the audit does not claim that these are gold labels.
CATEGORY_PATTERNS = {
    "admission_or_diagnosis": re.compile(
        r"\b(admit|admission|present|diagnos|exacerbation|failure|infection|"
        r"pneumonia|sepsis|stroke|infarct|injury|acute|chronic)\w*\b", re.I
    ),
    "treatment_or_procedure": re.compile(
        r"\b(treat|receive|given|start|underwent|procedure|surgery|diures|"
        r"antibiotic|intubat|ventilat|dialysis|transfus|catheter|iv )\w*\b", re.I
    ),
    "medication": re.compile(
        r"\b(medication|medications|dose|mg|daily|bid|tid|lasix|furosemide|"
        r"insulin|metoprolol|lisinopril|aspirin|warfarin|heparin)\b", re.I
    ),
    "complication_or_change": re.compile(
        r"\b(complicat|develop|worsen|improv|hypotension|bleed|arrest|"
        r"delirium|kidney|creatinine|fever)\w*\b", re.I
    ),
    "discharge_or_followup": re.compile(
        r"\b(discharge|disposition|follow[ -]?up|home|rehab|facility|"
        r"outpatient|appointment|pcp)\w*\b", re.I
    ),
}


def words(text: str) -> list[str]:
    return [
        token.lower()
        for token in re.findall(r"\b[a-zA-Z][a-zA-Z0-9-]*\b", text)
        if len(token) > 2 and token.lower() not in STOPWORDS
    ]


def sentences(text: str) -> list[str]:
    return [item.strip() for item in re.split(r"(?<=[.!?])\s+", text) if item.strip()]


def category_sentence_coverage(reference: str, summary: str) -> dict[str, tuple[int, int]]:
    """Return (matched reference sentences, category-marked reference sentences)."""
    summary_terms = set(words(summary))
    results: dict[str, tuple[int, int]] = {}
    for category, pattern in CATEGORY_PATTERNS.items():
        candidates = [item for item in sentences(reference) if pattern.search(item)]
        matched = 0
        for item in candidates:
            item_terms = set(words(item))
            # Require two shared content terms where possible. This prevents a
            # generic word such as "discharged" alone from counting as coverage.
            minimum = 1 if len(item_terms) < 4 else 2
            if len(item_terms & summary_terms) >= minimum:
                matched += 1
        results[category] = (matched, len(candidates))
    return results


def load_outputs(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["outputs"]


def audit_experiment(name: str, output_paths: list[Path], report_path: Path | None) -> dict:
    result: dict = {"experiment": name, "models": {}}
    scores = json.loads(report_path.read_text(encoding="utf-8"))["model_scores"] if report_path else {}

    for file_path in output_paths:
        records = load_outputs(file_path)
        model_id = records[0]["model"]
        model = model_label(model_id)
        totals: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        lengths = []
        per_case = []
        for record in records:
            lengths.append(len(re.findall(r"\b[\w'-]+\b", record["summary"])))
            case_counts = category_sentence_coverage(record["reference_summary"], record["summary"])
            per_case.append({"case_id": record["case_id"],
                             "category_counts": {c: list(v) for c, v in case_counts.items()}})
            for category, (matched, possible) in case_counts.items():
                totals[category][0] += matched
                totals[category][1] += possible

        result["models"][model] = {
            "model_id": model_id,
            "n_cases": len(records),
            "mean_words": round(sum(lengths) / len(lengths), 1),
            # The original code used sorted(...)[n // 2] (upper median for even n);
            # kept for reproducibility, and the true median is reported alongside.
            "median_words": sorted(lengths)[len(lengths) // 2],
            "median_words_exact": statistics.median(lengths),
            "reference_cue_coverage": {
                category: {
                    "matched_reference_sentences": matched,
                    "category_reference_sentences": possible,
                    "percent": round(100 * matched / possible, 1) if possible else None,
                }
                for category, (matched, possible) in totals.items()
            },
            "reference_metrics": {k: v for k, v in scores.get(model_id, {}).items() if k != "per_case"},
            "per_case": per_case,
        }
    return result


def markdown_report(audits: list[dict]) -> str:
    lines = [
        "# Automated reference-content audit",
        "",
        "**Scope:** MIMIC-IV-Ext-BHC test cases per experiment. This is a lexical reference-cue proxy: it does not "
        "verify clinical factuality, clinical importance, paraphrases, negation, or hallucinations. See the "
        "semantic (NLI) coverage from factuality.py for paraphrase-aware results.",
        "",
    ]
    for audit in audits:
        models = list(audit["models"])
        lines.extend([f"## {audit['experiment']}", "",
                      "| Category | " + " | ".join(models) + " |",
                      "|---|" + "---:|" * len(models)])
        for category in CATEGORY_PATTERNS:
            cells = []
            for model in models:
                item = audit["models"][model]["reference_cue_coverage"][category]
                pct = f"{item['percent']:.1f}%" if item["percent"] is not None else "n/a"
                cells.append(f"{pct} ({item['matched_reference_sentences']}/{item['category_reference_sentences']})")
            lines.append(f"| {category.replace('_', ' ').title()} | " + " | ".join(cells) + " |")
        lines.extend(["", "| Model | Mean words | Median words | ROUGE-1 | ROUGE-L | BERTScore F1 |",
                      "|---|---:|---:|---:|---:|---:|"])
        for model in models:
            values = audit["models"][model]
            metric = values["reference_metrics"]

            def fmt(key: str) -> str:
                return f"{metric[key]:.2f}" if metric.get(key) is not None else "n/a"

            lines.append(f"| {model} | {values['mean_words']:.1f} | {values['median_words_exact']} | "
                         f"{fmt('mean_rouge1_f1')} | {fmt('mean_rougeL_f1')} | {fmt('mean_bertscore_f1')} |")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--run", nargs="+", action="append", metavar="ARG",
                        help="NAME EVALUATION_JSON OUTPUT_JSON [OUTPUT_JSON ...]; repeat per experiment")
    args = parser.parse_args()
    root = args.root
    if args.run:
        audits = [audit_experiment(run[0], [Path(p) for p in run[2:]], Path(run[1])) for run in args.run]
    else:  # the two experiments of the submitted paper
        audits = [
            audit_experiment("Experiment 1 — natural generation",
                             [root / "data/outputs/bhc_llama32_3b.json", root / "data/outputs/bhc_medgemma_4b.json"],
                             root / "results/bhc_evaluation.json"),
            audit_experiment("Experiment 2 — requested 100–140 words",
                             [root / "data/outputs/bhc_length100_140_llama32_3b.json",
                              root / "data/outputs/bhc_length100_140_medgemma_4b.json"],
                             root / "results/bhc_length100_140_evaluation.json"),
        ]
    output = args.out or root / "results/automated_reference_content_audit.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(audits, indent=2), encoding="utf-8")
    markdown = output.with_suffix(".md")
    markdown.write_text(markdown_report(audits), encoding="utf-8")
    print(f"Wrote {output}")
    print(f"Wrote {markdown}")


if __name__ == "__main__":
    main()
