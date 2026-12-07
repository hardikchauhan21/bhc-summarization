# Response to Review 1: code changes

Each review point, what was changed in the code, and what still needs a person
(you, your co-author or a clinician). "Paper" items are wording changes the code
cannot make.

## Mandatory items (the reviewer's list of 8)

| Mandatory item | Reviewer asked for | Done in code | Still needs |
|---|---|---|---|
| 1 | Gemma 3 4B control for MedGemma 4B | `bhc_config.py` adds `gemma3:4b`; `PRIMARY_CONTRAST = medgemma vs gemma3`; `run_experiments.sh` runs all models with identical prompt, options and cases; `generate_summaries.py` records Ollama version, digest, parameter size and **quantisation level** of each model so "identical conditions" can be shown in a table | Pull `gemma3:4b` at the same quantisation as MedGemma; run it |
| 2 | 500–1,000 cases | `prepare_bhc_benchmark.py --n-cases 500` (the default; 1,000 also works). Same filter, same seed and shuffle, so **the first 100 cases are exactly the paper's 100** (checked); each case has `sample_rank` | Run generation (hours) |
| 3 | Factuality / hallucination evaluation | New `factuality.py faithfulness`: every generated sentence is checked against the source note with an NLI model → supported / unsupported (possible hallucination) / contradicted; plus medication names, doses and (with scispaCy) diagnoses mentioned in the summary but absent from the note, and negation-polarity mismatches. Per-case results feed `stats.py` | Validate the automatic flags against the clinician labels (report agreement) |
| 4 | Clinician evaluation of a subset | New `clinician_review.py export-summaries`: 50 stratified cases, all models, blinded and shuffled per case, one Excel workbook per rater (1–5 ratings for factual correctness, completeness, conciseness, coherence, usefulness; harmful-error yes/no; error log with type + severity). `analyze` gives means, **inter-rater agreement** (Cohen's kappa, quadratic-weighted for ratings) and paired model comparisons | Two clinicians to fill the workbooks |
| 5 | Clinically validate the Phase 1 checklist | `clinician_review.py export-checklist` writes every expected fact with columns for validity, importance (critical / important / optional), category, extra synonyms and negation handling. `stats.py --phase1 ... --fact-weights` then gives **importance-weighted** coverage (3/2/1, invalid facts dropped) | A clinician to fill the CSV |
| 6 | Length-controlled comparison | `evaluate_bhc.py`: ROUGE precision and recall reported separately, and **length-normalised ROUGE** (score ÷ score of random same-length extracts from the source, the correction of ref. [36]). `stats.py`: length-matched subset (models within 20% length of each other), length-band table, Spearman ρ with generated/reference length, reference-length tertiles | Report in Results |
| 7 | Semantic / clinical factuality metrics | `factuality.py coverage`: the per-category reference coverage of Table VII, but using NLI entailment instead of shared keywords, so paraphrases ("heart attack" / "myocardial infarction") count. Same categories, so lexical and semantic tables sit side by side | — |
| 8 | Change title and conclusions | Not code | See "Paper wording" below |

## Other points

| Review point | Point | What was done |
|---|---|---|
| 5 (selection bias) | Long admissions excluded | `prepare_bhc_benchmark.py --long-output` samples 100 of the excluded over-length cases; `generate_summaries.py --long-strategy hierarchical` summarises each chunk into facts, then writes the BHC from those facts. Every case gets a short/medium/long input stratum and `stats.py` reports differences per stratum |
| 8 (BERTScore) | Stronger encoder | `evaluate_bhc.py --bert-model` takes several encoders in one run; `run_experiments.sh` uses DistilBERT (as published), RoBERTa-large (BERTScore's recommended default) and Bio_ClinicalBERT |
| 10 | Redesign E2 length experiment | Length conditions: unconstrained, 75–100, 100–140 (= E2), 150–200 words and **adaptive**: a target length predicted from the input length only, using a regression fitted on cases outside the evaluation sample (so no reference information leaks in) |
| 12 | Another medical model | Med42 8B is in `bhc_config.py`; uncomment one line in `run_experiments.sh` |
| 13 | Prompt robustness | Five prompt variants besides the original: minimal, structured clinical, checklist-guided, few-shot (examples taken from outside the sample; overlap is checked) and explicit "do not hallucinate". Run on the first 200 cases |
| 14 | Greedy only | `--decoding low_temp` (temperature 0.3, top-p 0.9) with seeds 42/43/44. Ollama has no beam search, so state that in the paper |
| 15 | Medication / follow-up omissions | No code change needed: these numbers now also come with CIs (lexical and semantic) and with unsupported-medication rates. Worth moving into the abstract |
| 16 | Severity-weighted errors | Clinician error log uses minor (1) / moderate (3) / potentially harmful (5); `analyze` reports the weighted error burden per summary and compares models |
| 17 | Effect sizes, CIs for coverage | `stats.py` adds matched-pairs rank-biserial r and Cohen's d_z for every measure, and bootstrap CIs for every coverage difference (pooled %, cases resampled) |
| 20 | Code availability | README with exact commands, `requirements.txt`, one script for the whole grid, every output file stores prompt hash, options, seed, model digest and quantisation. Run `pip freeze > results/revised/pip_freeze.txt` and publish the repo without any MIMIC data |

Other fixes found while revising:
- **Silent truncation check.** Ollama cuts over-long prompts without an error. Each output now records `prompt_tokens` and flags `context_truncated` and `output_truncated` (hit the 1,024-token cap).
- `--resume` now refuses to mix runs made with different settings, and files are written atomically.
- `audit_reference_content.py` works for any number of models; its old median was the upper middle value for even n. The old value is kept and the true median is added.
- `evaluate_bhc.py` refuses duplicate case IDs in one model's outputs.

## Changes that could alter reported results

1. **More cases.** Means, CIs and p values for 500 cases will differ from the 100-case numbers. Because the first 100 cases are unchanged, you can still report the original 100 as a subset.
2. **Bootstrap implementation.** `stats.py` uses numpy percentile bootstrap (seed 42). If your original CIs came from a different script, re-running them gives slightly different second decimals. Use the new numbers throughout for consistency.
3. **Holm families.** Holm is applied within the paper's 5 measures (ROUGE-1/2/L, sentence BLEU, BERTScore), and separately within the new secondary measures, so adding measures does not change the paper's adjusted p values.
4. **BERTScore encoders.** RoBERTa-large and Bio_ClinicalBERT give different absolute values from DistilBERT. DistilBERT is still computed under the same key.
5. **Regenerating with the same settings** gives the same request as before, but a newer Ollama version or updated model files can change outputs. Compare the recorded digests.
6. **No change** to the original prompts, decoding options, sampling rule, ROUGE/BLEU settings or lexical coverage rule.

## Paper wording (reviewer points 1 and 19)

- Title, unless the Gemma 3 vs MedGemma result supports a domain claim: "Zero-Shot Brief Hospital Course Generation with Small Local Language Models: A Comparative Evaluation of Llama 3.2 3B, Gemma 3 4B and MedGemma 4B".
- Conclusion (reviewer's wording, adjusted once Gemma 3 is added): "Under the evaluated zero-shot conditions, MedGemma 4B did not outperform Llama 3.2 3B; because the models differ in architecture, base training, instruction tuning and quantisation characteristics, this result should not be interpreted as evidence that medical-domain adaptation is generally ineffective." The Gemma 3 4B vs MedGemma 4B result is the one that speaks to medical adaptation directly.
- Methods should say: greedy and sampled decoding; no beam search in Ollama; the NLI factuality check is automatic and was validated against clinician labels.

## What was tested

I tested everything on synthetic data with a stand-in Ollama server: sampling (including the check that the first 100 cases match the original algorithm), generation under every option, resume safety, evaluation, entity-based factuality checks, the audit, statistics, and the full clinician workbook round trip. The NLI and BERTScore model downloads could not be run in my sandbox, so the NLI logic was tested with a mock model. Run `N=100` on your Mac first to confirm these steps.
