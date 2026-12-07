#!/usr/bin/env python3
"""Paired statistics for every model comparison (review points 9, 17, 6).

For each pair of models (e.g. MedGemma 4B vs Gemma 3 4B) and each per-case
measure it reports: mean paired difference, 10,000-resample bootstrap 95% CI,
two-sided Wilcoxon signed-rank p, Holm-adjusted p (within the comparison),
number of cases favouring each model, and EFFECT SIZES - matched-pairs
rank-biserial correlation and Cohen's d_z (review 17).

It also produces:
  * CIs and effect sizes for CONTENT-COVERAGE differences (lexical and
    semantic reference coverage; Phase 1 checklist coverage), by bootstrapping
    cases and recomputing the pooled percentages (review 17).
  * IMPORTANCE-WEIGHTED Phase 1 coverage when a clinician-validated fact file
    is given (critical = 3, important = 2, optional = 1; facts judged invalid
    are dropped) (review 6).
  * LENGTH analyses (review 9): Spearman rho of each score with generated and
    reference length; differences stratified by input-length stratum and by
    reference-length tertile; a length-matched subset in which the two
    models' summaries differ by <= 20% in length; and a summary-length-band
    table.

Example:
  python src/stats.py --eval results/E1_eval.json --faithfulness results/E1_faith.json \
      --audit results/E1_audit.json --pair medgemma:4b gemma3:4b --pair llama3.2:3b medgemma:4b \
      --out results/E1_stats.json
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy import stats as sps

from bhc_config import model_label

DEFAULT_METRICS = ["rouge1_f1", "rouge2_f1", "rougeL_f1", "bleu", "bertscore_f1",
                   "rouge1_length_normalised", "rouge1_recall", "rouge1_precision", "summary_words"]
FAITH_METRICS = ["supported_pct", "unsupported_pct", "contradicted_pct", "n_unsupported_medications",
                 "n_unsupported_doses", "n_polarity_mismatches"]
# Holm correction is applied within this primary family (the five measures of
# the submitted paper) and separately within the remaining secondary measures,
# so adding new measures does not change the paper's adjusted p values.
PRIMARY = {"rouge1_f1", "rouge2_f1", "rougeL_f1", "bleu", "bertscore_f1"}
WEIGHTS = {"critical": 3.0, "important": 2.0, "optional": 1.0}


# ---------------------------------------------------------------------------
# Core paired statistics
# ---------------------------------------------------------------------------
def bootstrap_ci(values: list[float], n_boot: int, seed: int) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean (cases resampled with replacement)."""
    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for start in range(0, n_boot, 1000):  # chunked to bound memory for n = 1,000+
        stop = min(n_boot, start + 1000)
        means[start:stop] = arr[rng.integers(0, len(arr), (stop - start, len(arr)))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def paired(a: list[float], b: list[float], n_boot: int, seed: int) -> dict[str, Any]:
    d = [x - y for x, y in zip(a, b)]
    n = len(d)
    mean = statistics.fmean(d)
    low, high = bootstrap_ci(d, n_boot, seed)
    nonzero = [x for x in d if x != 0]
    if nonzero:
        p = float(sps.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided").pvalue)
        ranks = sps.rankdata([abs(x) for x in nonzero])
        w_plus = float(sum(r for r, x in zip(ranks, nonzero) if x > 0))
        w_minus = float(sum(r for r, x in zip(ranks, nonzero) if x < 0))
        rank_biserial = (w_plus - w_minus) / (w_plus + w_minus)
    else:
        p, w_plus, rank_biserial = 1.0, 0.0, 0.0
    sd = statistics.stdev(d) if n > 1 else 0.0
    return {
        "n": n, "mean_a": round(statistics.fmean(a), 4), "mean_b": round(statistics.fmean(b), 4),
        "mean_diff": round(mean, 4), "ci95": [round(low, 4), round(high, 4)],
        "p_wilcoxon": p, "W_plus": w_plus,
        "a_higher": sum(x > 0 for x in d), "b_higher": sum(x < 0 for x in d), "ties": sum(x == 0 for x in d),
        "rank_biserial_r": round(rank_biserial, 4),
        "cohens_dz": round(mean / sd, 4) if sd else None,
    }


def holm(pvalues: list[float]) -> list[float]:
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def pooled_bootstrap(case_ids: list[str], counts_a: dict[str, tuple[float, float]],
                     counts_b: dict[str, tuple[float, float]], n_boot: int, seed: int) -> dict[str, Any]:
    """Difference in pooled percentage (sum hits / sum totals), cases resampled in pairs."""
    def pct(ids: list[str], counts: dict[str, tuple[float, float]]) -> float:
        hit = sum(counts[i][0] for i in ids)
        tot = sum(counts[i][1] for i in ids)
        return 100 * hit / tot if tot else float("nan")

    ids = [i for i in case_ids if counts_a[i][1] > 0 or counts_b[i][1] > 0]
    if not ids:
        return {"n_cases": 0}
    observed = pct(ids, counts_a) - pct(ids, counts_b)
    ha, ta = (np.array([counts_a[i][k] for i in ids], dtype=float) for k in (0, 1))
    hb, tb = (np.array([counts_b[i][k] for i in ids], dtype=float) for k in (0, 1))
    idx = np.random.default_rng(seed).integers(0, len(ids), (n_boot, len(ids)))
    with np.errstate(invalid="ignore", divide="ignore"):
        diffs = 100 * ha[idx].sum(1) / ta[idx].sum(1) - 100 * hb[idx].sum(1) / tb[idx].sum(1)
    diffs = diffs[~np.isnan(diffs)]
    low, high = np.percentile(diffs, [2.5, 97.5])
    # Per-case proportions give a paired test + effect size for the same difference.
    per_a = [counts_a[i][0] / counts_a[i][1] if counts_a[i][1] else 0.0 for i in ids]
    per_b = [counts_b[i][0] / counts_b[i][1] if counts_b[i][1] else 0.0 for i in ids]
    test = paired([100 * x for x in per_a], [100 * x for x in per_b], 1000, seed)
    return {"n_cases": len(ids), "pct_a": round(pct(ids, counts_a), 2), "pct_b": round(pct(ids, counts_b), 2),
            "diff_pct_points": round(observed, 2),
            "ci95": [round(float(low), 2), round(float(high), 2)],
            "p_wilcoxon_per_case": test["p_wilcoxon"], "rank_biserial_r": test["rank_biserial_r"]}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_model_scores(paths: list[Path], tagged: list[tuple[str, Path]] | None = None) -> dict[str, dict[str, dict[str, Any]]]:
    """model_id -> case_id -> merged per-case record (scores from all files).

    Tagged files get their model ids prefixed "TAG|", so the same model under two
    conditions (e.g. E2|medgemma:4b vs E1|medgemma:4b) can be compared.
    """
    merged: dict[str, dict[str, dict[str, Any]]] = defaultdict(lambda: defaultdict(dict))
    for tag, path in [("", p) for p in paths] + list(tagged or []):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for model, block in payload["model_scores"].items():
            key = f"{tag}|{normalise_id(model)}" if tag else normalise_id(model)
            for case in block["per_case"]:
                merged[key][str(case["case_id"])].update(case)
    return merged


def normalise_id(model: str) -> str:
    if "|" in model:
        tag, rest = model.split("|", 1)
        return f"{tag}|{rest.removeprefix('ollama:')}"
    return model.removeprefix("ollama:")


def load_audit_counts(path: Path) -> dict[str, dict[str, dict[str, tuple[float, float]]]]:
    """model_id -> category -> case_id -> (hits, total). Works for lexical audit and semantic coverage."""
    out: dict[str, dict[str, dict[str, tuple[float, float]]]] = defaultdict(lambda: defaultdict(dict))
    payload = json.loads(path.read_text(encoding="utf-8"))
    blocks = []
    if isinstance(payload, list):  # audit_reference_content.py output (list of experiments)
        for experiment in payload:
            blocks.extend((m["model_id"], m["per_case"]) for m in experiment["models"].values())
    else:  # factuality.py coverage output
        blocks.extend((model, block["per_case"]) for model, block in payload["model_scores"].items())
    for model, per_case in blocks:
        for case in per_case:
            totals = [0, 0]
            for category, (hit, total) in case["category_counts"].items():
                out[normalise_id(model)][category][str(case["case_id"])] = (hit, total)
                totals[0] += hit
                totals[1] += total
            out[normalise_id(model)]["all_categories"][str(case["case_id"])] = tuple(totals)
    return out


def load_phase1(path: Path, weights_csv: Path | None) -> dict[str, dict[str, dict[str, tuple[float, float]]]]:
    """Phase 1 (audit.py) report -> model -> category -> case -> (weighted hits, weighted total)."""
    weights: dict[tuple[str, str], float] = {}
    if weights_csv:
        with weights_csv.open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row.get("clinician_valid", "yes").strip().lower() in ("no", "n", "0", "false"):
                    weights[(row["case_id"], row["fact_id"])] = 0.0
                else:
                    importance = row.get("clinician_importance", "").strip().lower()
                    weights[(row["case_id"], row["fact_id"])] = WEIGHTS.get(importance, 1.0)
    report = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: [0.0, 0.0])))
    for item in report["per_output"]:
        model, case_id = normalise_id(item["model"]), str(item["case_id"])
        for check in item["checks"]:
            w = weights.get((case_id, check["fact_id"]), 1.0)
            for category in (check["category"], "all_categories"):
                cell = out[model][category][case_id]
                cell[0] += w * int(check["present"])
                cell[1] += w
    return {m: {c: {i: tuple(v) for i, v in cases.items()} for c, cases in cats.items()} for m, cats in out.items()}


def display_label(model: str) -> str:
    if "|" in model:
        tag, rest = model.split("|", 1)
        return f"{model_label(rest)} ({tag})"
    return model_label(model)


# ---------------------------------------------------------------------------
# Analyses
# ---------------------------------------------------------------------------
def compare_metrics(a: dict[str, dict], b: dict[str, dict], metrics: list[str], n_boot: int, seed: int,
                    subset: Callable[[str], bool] = lambda _: True) -> dict[str, Any]:
    ids = sorted(i for i in set(a) & set(b) if subset(i))
    results: dict[str, Any] = {}
    for metric in metrics:
        pairs = [(a[i][metric], b[i][metric]) for i in ids
                 if a[i].get(metric) is not None and b[i].get(metric) is not None]
        if len(pairs) >= 5:
            results[metric] = paired([x for x, _ in pairs], [y for _, y in pairs], n_boot, seed)
    for family in (PRIMARY, None):
        names = [n for n in results if (n in PRIMARY) == (family is not None)]
        for name, adj in zip(names, holm([results[n]["p_wilcoxon"] for n in names])):
            results[name]["p_holm"] = adj
            results[name]["holm_family"] = "primary" if family is not None else "secondary"
    return results


def spearman_table(scores: dict[str, dict], metrics: list[str]) -> dict[str, Any]:
    out = {}
    for metric in metrics:
        rows = [c for c in scores.values() if c.get(metric) is not None]
        if len(rows) < 5:
            continue
        entry = {}
        for length_key in ("summary_words", "reference_words", "input_tokens"):
            xs = [c[metric] for c in rows if c.get(length_key) is not None]
            ys = [c[length_key] for c in rows if c.get(length_key) is not None]
            if len(xs) >= 5 and metric != length_key:
                rho, p = sps.spearmanr(xs, ys)
                entry[length_key] = {"rho": round(float(rho), 3), "p": float(p)}
        out[metric] = entry
    return out


def length_bands(scores: dict[str, dict], metric: str) -> dict[str, Any]:
    bands = [(0, 75), (75, 125), (125, 200), (200, 10_000)]
    out = {}
    for low, high in bands:
        values = [c[metric] for c in scores.values()
                  if c.get(metric) is not None and low <= c.get("summary_words", -1) < high]
        out[f"{low}-{high if high < 10_000 else ''}"] = {
            "n": len(values), "mean": round(statistics.fmean(values), 3) if values else None}
    return out


def markdown(result: dict[str, Any]) -> str:
    lines = ["# Paired comparisons", ""]
    for comparison in result["comparisons"]:
        lines += [f"## {comparison['a_label']} minus {comparison['b_label']}", "",
                  "| Measure | Mean A | Mean B | Diff | 95% CI | p (Holm) | A>B / B>A | r_rb | d_z |",
                  "|---|---:|---:|---:|---|---:|---|---:|---:|"]
        for name, r in comparison["metrics"].items():
            lines.append(f"| {name} | {r['mean_a']:.2f} | {r['mean_b']:.2f} | {r['mean_diff']:.2f} | "
                         f"{r['ci95'][0]:.2f} to {r['ci95'][1]:.2f} | {r['p_holm']:.2g} | "
                         f"{r['a_higher']}/{r['b_higher']} | {r['rank_biserial_r']:.2f} | {r['cohens_dz']} |")
        for title, block in comparison.get("coverage", {}).items():
            lines += ["", f"### Coverage difference: {title}", "",
                      "| Category | A % | B % | Diff (pp) | 95% CI | r_rb |", "|---|---:|---:|---:|---|---:|"]
            for category, r in block.items():
                if r.get("n_cases"):
                    lines.append(f"| {category} | {r['pct_a']} | {r['pct_b']} | {r['diff_pct_points']} | "
                                 f"{r['ci95'][0]} to {r['ci95'][1]} | {r['rank_biserial_r']} |")
        lm = comparison.get("length_matched")
        if lm:
            lines += ["", f"### Length-matched subset (|length difference| <= 20%, n = {lm['n_cases']})", ""]
            for name, r in lm["metrics"].items():
                lines.append(f"- {name}: diff {r['mean_diff']:.2f} (95% CI {r['ci95'][0]:.2f} to {r['ci95'][1]:.2f}), "
                             f"Holm p = {r['p_holm']:.2g}")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval", type=Path, nargs="*", default=[], help="evaluate_bhc.py outputs")
    parser.add_argument("--eval-as", nargs=2, action="append", metavar=("TAG", "EVAL_JSON"), default=[],
                        help="Evaluation file whose models are renamed TAG|model, e.g. --eval-as E1 a.json "
                             "--eval-as E2 b.json --pair E2|medgemma:4b E1|medgemma:4b")
    parser.add_argument("--faithfulness", type=Path, nargs="*", default=[], help="factuality.py faithfulness")
    parser.add_argument("--audit", type=Path, help="audit_reference_content.py JSON (one experiment)")
    parser.add_argument("--semantic-coverage", type=Path, help="factuality.py coverage JSON")
    parser.add_argument("--phase1", type=Path, help="audit.py report JSON (Phase 1 checklist)")
    parser.add_argument("--fact-weights", type=Path, help="Clinician-validated checklist CSV")
    parser.add_argument("--pair", nargs=2, action="append", metavar=("MODEL_A", "MODEL_B"), required=True)
    parser.add_argument("--metrics", nargs="+", default=DEFAULT_METRICS)
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-rank", type=int, help="Only cases with sample_rank < N (100 = the original paper sample)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    scores = load_model_scores(args.eval + args.faithfulness, [(t, Path(p)) for t, p in args.eval_as])
    if args.max_rank is not None:
        keep = {cid for cases in scores.values() for cid, c in cases.items()
                if c.get("sample_rank") is not None and c["sample_rank"] < args.max_rank}
        scores = {m: {cid: c for cid, c in cases.items() if cid in keep} for m, cases in scores.items()}
    metrics = args.metrics + ([m for m in FAITH_METRICS if m not in args.metrics] if args.faithfulness else [])
    coverage_sources = {}
    if args.audit:
        coverage_sources["lexical reference coverage"] = load_audit_counts(args.audit)
    if args.semantic_coverage:
        coverage_sources["semantic (NLI) reference coverage"] = load_audit_counts(args.semantic_coverage)
    if args.phase1:
        label = "Phase 1 checklist" + (" (importance-weighted)" if args.fact_weights else "")
        coverage_sources[label] = load_phase1(args.phase1, args.fact_weights)

    comparisons = []
    for model_a, model_b in args.pair:
        a, b = scores.get(normalise_id(model_a)), scores.get(normalise_id(model_b))
        if a is None or b is None:
            raise SystemExit(f"Model not found. Available: {sorted(scores)}")
        comparison: dict[str, Any] = {
            "a": model_a, "b": model_b, "a_label": display_label(model_a), "b_label": display_label(model_b),
            "metrics": compare_metrics(a, b, metrics, args.n_boot, args.seed),
        }
        # Stratified by input-length stratum and by reference-length tertile (review 5, 9).
        strata: dict[str, Any] = {}
        for stratum in ("short", "medium", "long", "over_limit"):
            res = compare_metrics(a, b, ["rouge1_f1", "rouge1_length_normalised", "bertscore_f1"], args.n_boot,
                                  args.seed, lambda i, s=stratum: a[i].get("input_stratum") == s)
            if res:
                strata[f"input_{stratum}"] = res
        ref_lengths = sorted(a[i]["reference_words"] for i in a if a[i].get("reference_words"))
        if len(ref_lengths) >= 15:
            cut1, cut2 = statistics.quantiles(ref_lengths, n=3)
            for name, test in (("ref_short", lambda w: w <= cut1), ("ref_medium", lambda w: cut1 < w <= cut2),
                               ("ref_long", lambda w: w > cut2)):
                strata[name] = compare_metrics(a, b, ["rouge1_f1", "rouge1_length_normalised"], args.n_boot,
                                               args.seed, lambda i, t=test: t(a[i].get("reference_words", 0)))
        comparison["strata"] = strata
        # Length-matched subset (review 9).
        def similar_length(i: str) -> bool:
            la, lb = a[i].get("summary_words"), b[i].get("summary_words")
            return bool(la and lb and abs(la - lb) / max(la, lb) <= 0.2)
        matched_ids = [i for i in set(a) & set(b) if similar_length(i)]
        if len(matched_ids) >= 10:
            comparison["length_matched"] = {
                "n_cases": len(matched_ids),
                "metrics": compare_metrics(a, b, ["rouge1_f1", "rougeL_f1", "bertscore_f1"], args.n_boot,
                                           args.seed, similar_length)}
        # Coverage differences with CIs (review 17) and weighted Phase 1 (review 6).
        coverage: dict[str, Any] = {}
        for title, source in coverage_sources.items():
            ca, cb = source.get(normalise_id(model_a)), source.get(normalise_id(model_b))
            if not ca or not cb:
                continue
            coverage[title] = {}
            for category in sorted(set(ca) & set(cb)):
                ids = sorted(set(ca[category]) & set(cb[category]))
                coverage[title][category] = pooled_bootstrap(ids, ca[category], cb[category],
                                                             min(args.n_boot, 2000), args.seed)
        comparison["coverage"] = coverage
        comparisons.append(comparison)

    per_model = {model: {"spearman_with_length": spearman_table(cases, ["rouge1_f1", "bertscore_f1", "unsupported_pct"]),
                         "rouge1_by_summary_length_band": length_bands(cases, "rouge1_f1")}
                 for model, cases in scores.items()}
    result = {"n_boot": args.n_boot, "seed": args.seed, "comparisons": comparisons, "per_model": per_model}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    args.out.with_suffix(".md").write_text(markdown(result), encoding="utf-8")
    print(f"Wrote {args.out} and {args.out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
