#!/usr/bin/env python3
"""Evaluate generated BHC summaries against clinician-authored BHC references.

Changes from the submitted version:
  * Several BERTScore encoders in one run (review 8). The default still
    includes distilbert-base-uncased so the published numbers are reproduced;
    add stronger general and clinical encoders, e.g.
        --bert-model distilbert-base-uncased roberta-large emilyalsentzer/Bio_ClinicalBERT
  * ROUGE precision and recall are kept, not only F1, so the length effect
    (short summaries -> low recall) can be shown directly (review 9).
  * Length-normalised ROUGE (Sun et al., ref [36]; review 9): each summary's
    score is divided by the mean score of random extracts from the same
    source note with the SAME number of words. A value of 1.0 means "no
    better than a random extract of equal length"; it lets models that write
    different lengths be compared fairly.
  * Word counts and length ratio per case, input stratum, truncation flags.

The output keeps every key of the old format, so app.py keeps working.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import sacrebleu
from rouge_score import rouge_scorer

WORD_RE = re.compile(r"\b[\w'-]+\b")
SENT_RE = re.compile(r"(?<=[.!?])\s+|\n+")

# bert_score needs to know which layer to use for models it does not list.
# Values follow the bert_score convention for the same architecture size.
BERT_LAYERS = {
    "emilyalsentzer/Bio_ClinicalBERT": 9,
    "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext": 9,
    "dmis-lab/biobert-base-cased-v1.2": 9,
}


def load_outputs(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload.get("outputs", payload) if isinstance(payload, dict) else payload


def word_count(text: str) -> int:
    return len(WORD_RE.findall(text))


def random_extract(source: str, n_words: int, rng: random.Random) -> str:
    """Random sentences from the source, in random order, cut to n_words words."""
    sentences = [s for s in SENT_RE.split(source) if word_count(s) >= 3]
    rng.shuffle(sentences)
    words: list[str] = []
    for sentence in sentences:
        words.extend(sentence.split())
        if len(words) >= n_words:
            break
    return " ".join(words[:n_words])


def _patch_bert_score_truncation() -> None:
    """Some hub models (e.g. Bio_ClinicalBERT) do not declare model_max_length,
    so bert_score does not truncate and long BHCs crash the 512-position model.
    Cap the tokenizer at 512 tokens, as for the built-in BERT models."""
    import sys
    import bert_score.score  # noqa: F401  (ensures the module is loaded)
    module = sys.modules["bert_score.score"]
    if getattr(module, "_bhc_patched", False):
        return
    original = module.get_tokenizer

    def get_tokenizer(*args, **kwargs):
        tokenizer = original(*args, **kwargs)
        if not tokenizer.model_max_length or tokenizer.model_max_length > 100_000:
            tokenizer.model_max_length = 512
        return tokenizer

    module.get_tokenizer = get_tokenizer
    module._bhc_patched = True


def bertscore_f1(candidates: list[str], references: list[str], model: str, batch_size: int) -> list[float]:
    from bert_score import score as bertscore  # imported lazily: heavy

    _patch_bert_score_truncation()

    kwargs: dict[str, Any] = {"model_type": model, "lang": "en", "batch_size": batch_size, "verbose": False}
    if model in BERT_LAYERS:
        kwargs["num_layers"] = BERT_LAYERS[model]
    _, _, f1 = bertscore(candidates, references, **kwargs)
    return [value * 100 for value in f1.tolist()]


def bert_key(model: str) -> str:
    return "bertscore_f1" if model == "distilbert-base-uncased" else \
        "bertscore_f1__" + re.sub(r"[^a-z0-9]+", "_", model.lower()).strip("_")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outputs", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bert-model", nargs="+", default=["distilbert-base-uncased"])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--cases", type=Path, help="Cases JSON (needed for length-normalised ROUGE)")
    parser.add_argument("--random-draws", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-bertscore", action="store_true")
    args = parser.parse_args()

    sources: dict[str, str] = {}
    if args.cases:
        payload = json.loads(args.cases.read_text(encoding="utf-8"))
        cases = payload["cases"] if isinstance(payload, dict) else payload
        sources = {str(c["case_id"]): c["source_note"] for c in cases}

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for path in args.outputs:
        for row in load_outputs(path):
            if not row.get("reference_summary"):
                raise ValueError(f"{path} has no reference_summary; use the BHC generator output.")
            grouped[row["model"]].append(row)

    # BERTScore results are cached per model and encoder, so a crash or a rerun
    # never recomputes encoders that already finished.
    cache_path = args.out.with_suffix(".bertscore_cache.json")
    cache: dict[str, list[float]] = json.loads(cache_path.read_text()) if cache_path.exists() else {}

    model_scores: dict[str, Any] = {}
    for model, rows in grouped.items():
        ids = [str(r["case_id"]) for r in rows]
        if len(set(ids)) != len(ids):
            raise ValueError(f"{model}: duplicate case_id values - did two runs get merged?")
        candidates = [row["summary"] for row in rows]
        references = [row["reference_summary"] for row in rows]
        bert: dict[str, list[float]] = {}
        if not args.skip_bertscore:
            for bert_model in args.bert_model:
                cache_key = f"{model}::{bert_model}::{len(rows)}"
                if cache_key not in cache:
                    print(f"BERTScore {bert_model} for {model} ...", flush=True)
                    cache[cache_key] = bertscore_f1(candidates, references, bert_model, args.batch_size)
                    args.out.parent.mkdir(parents=True, exist_ok=True)
                    cache_path.write_text(json.dumps(cache))
                bert[bert_key(bert_model)] = cache[cache_key]

        per_case = []
        for index, row in enumerate(rows):
            rouge = scorer.score(row["reference_summary"], row["summary"])
            bleu = sacrebleu.sentence_bleu(row["summary"], [row["reference_summary"]]).score
            n_words = word_count(row["summary"])
            ref_words = word_count(row["reference_summary"])
            item = {
                "case_id": row["case_id"], "bleu": round(bleu, 4),
                "rouge1_f1": round(rouge["rouge1"].fmeasure * 100, 4),
                "rouge2_f1": round(rouge["rouge2"].fmeasure * 100, 4),
                "rougeL_f1": round(rouge["rougeL"].fmeasure * 100, 4),
                "rouge1_precision": round(rouge["rouge1"].precision * 100, 4),
                "rouge1_recall": round(rouge["rouge1"].recall * 100, 4),
                "summary_words": n_words, "reference_words": ref_words,
                "length_ratio": round(n_words / ref_words, 4) if ref_words else None,
                "input_tokens": row.get("input_tokens"), "target_tokens": row.get("target_tokens"),
                "input_stratum": row.get("input_stratum"), "sample_rank": row.get("sample_rank"),
                "context_truncated": row.get("context_truncated"),
            }
            for key, values in bert.items():
                item[key] = round(values[index], 4)
            source = sources.get(str(row["case_id"]))
            if source and n_words:
                rng = random.Random(f"{args.seed}-{row['case_id']}-{n_words}")
                baseline = statistics.fmean(
                    scorer.score(row["reference_summary"], random_extract(source, n_words, rng))["rouge1"].fmeasure * 100
                    for _ in range(args.random_draws))
                item["rouge1_random_same_length"] = round(baseline, 4)
                item["rouge1_length_normalised"] = round(item["rouge1_f1"] / baseline, 4) if baseline else None
            per_case.append(item)

        def mean(key: str) -> float | None:
            values = [x[key] for x in per_case if x.get(key) is not None]
            return round(statistics.fmean(values), 4) if values else None

        summary = {
            "n_cases": len(rows),
            "corpus_bleu": round(sacrebleu.corpus_bleu(candidates, [references]).score, 4),
            "mean_rouge1_f1": mean("rouge1_f1"),
            "mean_rouge2_f1": mean("rouge2_f1"),
            "mean_rougeL_f1": mean("rougeL_f1"),
            "mean_rouge1_precision": mean("rouge1_precision"),
            "mean_rouge1_recall": mean("rouge1_recall"),
            "mean_summary_words": mean("summary_words"),
            "median_summary_words": statistics.median(x["summary_words"] for x in per_case),
            "mean_rouge1_length_normalised": mean("rouge1_length_normalised"),
            "n_context_truncated": sum(1 for x in per_case if x.get("context_truncated")),
        }
        for key in bert:
            summary[f"mean_{key}"] = mean(key)
        model_scores[model] = {**summary, "per_case": per_case}

    payload_out = {"dataset": "MIMIC-IV-Ext-BHC v1.2.0",
                   "metrics": {"BLEU": "SacreBLEU corpus BLEU", "ROUGE": "F1 with stemming",
                               "BERTScore": args.bert_model[0] if args.bert_model else None,
                               "BERTScore_models": args.bert_model,
                               "length_normalised": "ROUGE-1 F1 / ROUGE-1 F1 of random same-length "
                                                    "source extracts (Sun et al.)"},
                   "model_scores": model_scores}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload_out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved evaluation for {len(model_scores)} models to {args.out}")


if __name__ == "__main__":
    main()
