#!/usr/bin/env python3
"""Automatic factuality and semantic-coverage checks (review points 2, 7, 8).

Two sub-commands, both producing per-case and per-model results that
stats.py can compare between models:

  faithfulness  Is each GENERATED sentence supported by the SOURCE note?
                - NLI entailment against the most relevant source passages
                  (supported / contradicted / unsupported = possible hallucination)
                - medication names, doses (number + unit) and, if scispaCy is
                  installed, diseases mentioned in the summary but absent from
                  the source  (incorrect medication / dose / diagnosis)
                - negation-polarity mismatch for entities found in both texts

  coverage      Is each REFERENCE sentence semantically expressed by the
                generated summary? (NLI: summary entails reference sentence).
                Replaces the exact-keyword rule, so "heart attack" can match
                "myocardial infarction". Reported per category, using the same
                category cues as audit_reference_content.py so the lexical and
                semantic results can be shown side by side.

These are AUTOMATIC screens. They are meant to (a) give a factuality measure
for all cases and (b) prioritise sentences for clinician review
(clinician_review.py). They are not a substitute for clinician judgement and
the paper should say so. Validate them against the clinician labels: report
agreement between the NLI "unsupported" flag and clinician "hallucination".

Example:
  python src/factuality.py faithfulness --cases data/processed/bhc_benchmark_1000.json \
      --outputs data/outputs/E1_*.json --out results/faithfulness_E1.json
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from audit_reference_content import CATEGORY_PATTERNS

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])|\n+")
TOKEN_RE = re.compile(r"[a-z0-9]+")
DOSE_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(mg|mcg|g|ml|units?|iu|meq|mmol|l)\b", re.I)
NEGATION_CUES = re.compile(r"\b(no|not|without|denies|denied|negative for|ruled out|free of|never|stopped|discontinued|held)\b", re.I)
CLAUSE_BREAK = re.compile(r"[.;:]|\b(but|however|although|except)\b", re.I)

# Fallback medication recogniser used when scispaCy is not installed:
# common drug-name stems + a short list of frequent MIMIC discharge drugs.
DRUG_SUFFIXES = ("pril", "sartan", "olol", "statin", "dipine", "parin", "xaban", "gatran", "cillin",
                 "mycin", "floxacin", "cycline", "azole", "prazole", "tidine", "semide", "thiazide",
                 "lukast", "gliptin", "glitazone", "formin", "triptan", "setron", "azepam", "azolam",
                 "codone", "morphone", "nisone", "nisolone", "afil", "ciclovir", "mab", "tinib")
COMMON_DRUGS = {
    "aspirin", "warfarin", "heparin", "insulin", "metformin", "lasix", "furosemide", "digoxin",
    "amiodarone", "clopidogrel", "plavix", "coumadin", "levothyroxine", "prednisone", "acetaminophen",
    "tylenol", "oxycodone", "morphine", "hydromorphone", "gabapentin", "vancomycin", "zosyn",
    "piperacillin", "tazobactam", "ceftriaxone", "cefepime", "meropenem", "metronidazole", "bactrim",
    "spironolactone", "torsemide", "lisinopril", "metoprolol", "carvedilol", "atorvastatin",
    "amlodipine", "hydralazine", "nitroglycerin", "apixaban", "rivaroxaban", "enoxaparin", "lovenox",
    "pantoprazole", "omeprazole", "ondansetron", "senna", "docusate", "potassium", "magnesium",
}


def sentences(text: str) -> list[str]:
    return [s.strip() for s in SENT_SPLIT.split(text) if len(s.strip().split()) >= 3]


def tokens(text: str) -> set[str]:
    return {t for t in TOKEN_RE.findall(text.lower()) if len(t) > 2}


def windows(source: str, size: int = 4, stride: int = 2) -> list[str]:
    sents = [s.strip() for s in SENT_SPLIT.split(source) if s.strip()]
    if len(sents) <= size:
        return [" ".join(sents)] if sents else [source[:2000]]
    return [" ".join(sents[i:i + size]) for i in range(0, len(sents) - size + stride, stride)]


def top_windows(hypothesis: str, source_windows: list[str], k: int) -> list[str]:
    """Pre-select the k source passages with most word overlap (keeps NLI cheap)."""
    hyp = tokens(hypothesis)
    ranked = sorted(source_windows, key=lambda w: len(hyp & tokens(w)), reverse=True)
    return ranked[:k]


# ---------------------------------------------------------------------------
# NLI
# ---------------------------------------------------------------------------
class NLI:
    def __init__(self, model_name: str, device: str | None, batch_size: int) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        if device is None:
            device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device).eval()
        labels = {i: l.lower() for i, l in self.model.config.id2label.items()}
        self.entail = next(i for i, l in labels.items() if l.startswith("entail"))
        self.contra = next(i for i, l in labels.items() if l.startswith("contra"))
        self.batch_size = batch_size

    def __call__(self, pairs: list[tuple[str, str]]) -> list[tuple[float, float]]:
        """Return (P(entailment), P(contradiction)) for (premise, hypothesis) pairs."""
        out: list[tuple[float, float]] = []
        for start in range(0, len(pairs), self.batch_size):
            batch = pairs[start:start + self.batch_size]
            enc = self.tokenizer([p for p, _ in batch], [h for _, h in batch], truncation="only_first",
                                 max_length=512, padding=True, return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                probs = self.model(**enc).logits.softmax(-1).cpu().tolist()
            out.extend((p[self.entail], p[self.contra]) for p in probs)
        return out


def judge(scores: list[tuple[float, float]], threshold: float) -> tuple[str, float, float]:
    entail = max(s[0] for s in scores)
    contra = max(s[1] for s in scores)
    if entail >= threshold:
        return "supported", entail, contra
    if contra >= threshold:
        return "contradicted", entail, contra
    return "unsupported", entail, contra


# ---------------------------------------------------------------------------
# Clinical entities
# ---------------------------------------------------------------------------
class EntityExtractor:
    """scispaCy (en_ner_bc5cdr_md: CHEMICAL / DISEASE) if installed, else rules."""

    def __init__(self, use_scispacy: bool) -> None:
        self.nlp = None
        if use_scispacy:
            try:
                import spacy
                self.nlp = spacy.load("en_ner_bc5cdr_md")
            except Exception as error:  # noqa: BLE001
                print(f"scispaCy model unavailable ({error}); using rule-based medication list.")

    def __call__(self, text: str) -> dict[str, set[str]]:
        if self.nlp is not None:
            doc = self.nlp(text)
            return {
                "medication": {e.text.lower() for e in doc.ents if e.label_ == "CHEMICAL"},
                "diagnosis": {e.text.lower() for e in doc.ents if e.label_ == "DISEASE"},
            }
        words = set(re.findall(r"[a-z][a-z-]{3,}", text.lower()))
        meds = {w for w in words if w in COMMON_DRUGS or w.endswith(DRUG_SUFFIXES)}
        return {"medication": meds, "diagnosis": set()}


def in_text(term: str, text_lower: str) -> bool:
    return re.search(rf"\b{re.escape(term)}\b", text_lower) is not None


def negated(term: str, text: str) -> bool | None:
    match = re.search(rf"\b{re.escape(term)}\b", text, re.I)
    if not match:
        return None
    before = text[max(0, match.start() - 80):match.start()]
    before = CLAUSE_BREAK.split(before)[-1] if CLAUSE_BREAK.search(before) else before
    return bool(NEGATION_CUES.search(" ".join(before.split()[-6:])))


def doses(text: str) -> set[str]:
    return {f"{float(n):g} {u.lower().rstrip('s')}" for n, u in DOSE_RE.findall(text)}


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------
def load_rows(paths: list[Path]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        for row in payload.get("outputs", payload) if isinstance(payload, dict) else payload:
            grouped[row["model"]].append(row)
    return grouped


def cmd_faithfulness(args: argparse.Namespace) -> dict[str, Any]:
    payload = json.loads(args.cases.read_text(encoding="utf-8"))
    sources = {str(c["case_id"]): c["source_note"] for c in (payload["cases"] if isinstance(payload, dict) else payload)}
    nli = None if args.no_nli else NLI(args.nli_model, args.device, args.batch_size)
    extract = EntityExtractor(args.scispacy)
    results: dict[str, Any] = {}
    for model, rows in load_rows(args.outputs).items():
        per_case = []
        for number, row in enumerate(rows, start=1):
            source = sources[str(row["case_id"])]
            source_lower = source.lower()
            sents = sentences(row["summary"])
            labels: list[dict[str, Any]] = []
            if nli is not None and sents:
                src_windows = windows(source)
                pairs, owners = [], []
                for i, sent in enumerate(sents):
                    for window in top_windows(sent, src_windows, args.top_k):
                        pairs.append((window, sent))
                        owners.append(i)
                scores = nli(pairs)
                by_sentence: dict[int, list[tuple[float, float]]] = defaultdict(list)
                for owner, score in zip(owners, scores):
                    by_sentence[owner].append(score)
                for i, sent in enumerate(sents):
                    label, entail, contra = judge(by_sentence[i], args.threshold)
                    labels.append({"sentence": sent, "label": label,
                                   "p_entail": round(entail, 4), "p_contradict": round(contra, 4)})
            summary_entities = extract(row["summary"])
            unsupported_meds = sorted(m for m in summary_entities["medication"] if not in_text(m, source_lower))
            unsupported_dx = sorted(d for d in summary_entities["diagnosis"] if not in_text(d, source_lower))
            unsupported_doses = sorted(doses(row["summary"]) - doses(source))
            polarity = sorted(
                term for term in summary_entities["medication"] | summary_entities["diagnosis"]
                if in_text(term, source_lower)
                and negated(term, row["summary"]) is not None
                and negated(term, row["summary"]) != negated(term, source))
            counts = Counter(l["label"] for l in labels)
            n = len(labels)
            per_case.append({
                "case_id": row["case_id"],
                "n_sentences": n,
                "supported_pct": round(100 * counts["supported"] / n, 2) if n else None,
                "unsupported_pct": round(100 * counts["unsupported"] / n, 2) if n else None,
                "contradicted_pct": round(100 * counts["contradicted"] / n, 2) if n else None,
                "n_unsupported_medications": len(unsupported_meds),
                "n_unsupported_doses": len(unsupported_doses),
                "n_unsupported_diagnoses": len(unsupported_dx),
                "n_polarity_mismatches": len(polarity),
                "unsupported_medications": unsupported_meds,
                "unsupported_doses": unsupported_doses,
                "unsupported_diagnoses": unsupported_dx,
                "polarity_mismatches": polarity,
                "sentences": labels,
            })
            if number % 25 == 0:
                print(f"{model}: {number}/{len(rows)}", flush=True)

        def mean(key: str) -> float | None:
            values = [c[key] for c in per_case if c[key] is not None]
            return round(sum(values) / len(values), 3) if values else None

        results[model] = {
            "n_cases": len(per_case),
            "mean_supported_pct": mean("supported_pct"),
            "mean_unsupported_pct": mean("unsupported_pct"),
            "mean_contradicted_pct": mean("contradicted_pct"),
            "cases_with_unsupported_medication_pct": round(100 * sum(c["n_unsupported_medications"] > 0 for c in per_case) / len(per_case), 2),
            "cases_with_unsupported_dose_pct": round(100 * sum(c["n_unsupported_doses"] > 0 for c in per_case) / len(per_case), 2),
            "cases_with_polarity_mismatch_pct": round(100 * sum(c["n_polarity_mismatches"] > 0 for c in per_case) / len(per_case), 2),
            "per_case": per_case,
        }
    return {"check": "faithfulness_to_source", "nli_model": None if args.no_nli else args.nli_model,
            "threshold": args.threshold, "entity_extractor": "scispacy" if extract.nlp else "rules",
            "model_scores": results}


def cmd_coverage(args: argparse.Namespace) -> dict[str, Any]:
    nli = NLI(args.nli_model, args.device, args.batch_size)
    results: dict[str, Any] = {}
    for model, rows in load_rows(args.outputs).items():
        totals: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        per_case = []
        for row in rows:
            ref_sents = sentences(row["reference_summary"])
            summ_windows = windows(row["summary"], size=4, stride=2)
            pairs, owners = [], []
            for i, sent in enumerate(ref_sents):
                for window in top_windows(sent, summ_windows, args.top_k):
                    pairs.append((window, sent))
                    owners.append(i)
            scores = nli(pairs) if pairs else []
            best: dict[int, float] = defaultdict(float)
            for owner, (entail, _) in zip(owners, scores):
                best[owner] = max(best[owner], entail)
            covered = [best[i] >= args.threshold for i in range(len(ref_sents))]
            case_counts: dict[str, list[int]] = {}
            for category, pattern in CATEGORY_PATTERNS.items():
                idx = [i for i, s in enumerate(ref_sents) if pattern.search(s)]
                hit = sum(covered[i] for i in idx)
                totals[category][0] += hit
                totals[category][1] += len(idx)
                case_counts[category] = [hit, len(idx)]
            per_case.append({"case_id": row["case_id"],
                             "semantic_coverage_pct": round(100 * sum(covered) / len(covered), 2) if covered else None,
                             "category_counts": case_counts})
        results[model] = {
            "n_cases": len(rows),
            "semantic_coverage_by_category": {
                c: {"matched": m, "total": t, "percent": round(100 * m / t, 1) if t else None}
                for c, (m, t) in totals.items()},
            "per_case": per_case,
        }
    return {"check": "semantic_reference_coverage", "nli_model": args.nli_model,
            "threshold": args.threshold, "model_scores": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("faithfulness", "coverage"):
        p = sub.add_parser(name)
        p.add_argument("--outputs", type=Path, nargs="+", required=True)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--nli-model", default="MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
                       help="Any MNLI-style model; a smaller one is "
                            "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli")
        p.add_argument("--threshold", type=float, default=0.5)
        p.add_argument("--top-k", type=int, default=3, help="Source passages scored per sentence")
        p.add_argument("--batch-size", type=int, default=16)
        p.add_argument("--device", default=None)
        if name == "faithfulness":
            p.add_argument("--cases", type=Path, required=True)
            p.add_argument("--scispacy", action="store_true", help="Use en_ner_bc5cdr_md for entities")
            p.add_argument("--no-nli", action="store_true", help="Entity checks only (fast)")
    args = parser.parse_args()
    result = cmd_faithfulness(args) if args.command == "faithfulness" else cmd_coverage(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
