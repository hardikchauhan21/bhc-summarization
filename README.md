# Zero-shot Brief Hospital Course generation with small local models

Code for the comparison of small local LLMs (Llama 3.2 3B, Gemma 3 4B, MedGemma 4B,
optionally Med42 8B) for generating the Brief Hospital Course (BHC) of MIMIC-IV
discharge summaries, run entirely on one machine with Ollama. No patient data
leaves the machine and none is included in this repository (MIMIC-IV access
requires a PhysioNet credentialed-user agreement).

See `CHANGES.md` for how each point of the first review was addressed.

## Data access

This repository contains **code only**. It contains no MIMIC-IV notes, no
generated summaries, no case lists and no results derived from patient data.
To run it you must obtain the data yourself:

1. Become a credentialed user on [PhysioNet](https://physionet.org/) and
   complete the required human-subjects training.
2. Sign the data use agreement for
   [MIMIC-IV-Ext-BHC 1.2.0](https://physionet.org/content/labelled-notes-hospital-course/1.2.0/)
   and download the files.
3. Place the CSV under `data/raw/` as described below.

`data/` and `results/` are git-ignored. Do not commit or share notes,
model outputs or any file derived from them: the PhysioNet DUA forbids it.

## Setup

Exact package versions, Ollama version and model digests used for the paper are in
`environment/` (`pip_freeze.txt`, `ollama_models.md`).


```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ollama pull llama3.2:3b && ollama pull gemma3:4b && ollama pull medgemma:4b
ollama list            # note the IDs; generate_summaries.py also records digest + quantisation
```

Use the same quantisation for `gemma3:4b` and `medgemma:4b`. Check the
`quantization_level` field that `generate_summaries.py` writes into every output
file; if they differ, pull a matching tag (e.g. both Q4_K_M) and use that tag in
`bhc_config.py` and `run_experiments.sh`.

Place the MIMIC-IV-Ext-BHC 1.2.0 CSV at `data/raw/mimic-iv-bhc.csv`.

## Run everything

```bash
bash run_experiments.sh prepare    # 500 cases (first 100 = the paper's sample) + 100 over-length cases
bash run_experiments.sh generate   # all models x conditions; resumable, takes many hours
bash run_experiments.sh evaluate   # metrics, factuality, coverage, paired statistics
bash run_experiments.sh review     # blinded clinician workbooks + checklist validation CSV
```

Set `N=100 bash run_experiments.sh prepare` etc. for a quick check first.

## Scripts (src/)

| Script | Purpose |
|---|---|
| `bhc_config.py` | Single source of truth: models, prompt variants, length conditions, decoding settings |
| `prepare_bhc_benchmark.py` | Reproducible sampling (seed 42), input-length strata, over-length sample, adaptive-length model, few-shot examples |
| `generate_summaries.py` | Ollama generation with recorded provenance; prompt / length / decoding / long-input strategy options |
| `evaluate_bhc.py` | BLEU, ROUGE (P/R/F1), BERTScore with several encoders, length-normalised ROUGE |
| `factuality.py` | NLI-based source faithfulness (hallucination screen), medication/dose/diagnosis/negation checks, NLI semantic reference coverage |
| `audit_reference_content.py` | Lexical reference-sentence coverage by category (as in the paper), any number of models |
| `stats.py` | Paired bootstrap CIs, Wilcoxon + Holm, effect sizes, coverage-difference CIs, weighted Phase 1 coverage, length analyses |
| `clinician_review.py` | Blinded rater workbooks, error taxonomy with severity, inter-rater agreement, weighted error burden; checklist validation export |
| `audit.py`, `matching.py`, `build_checklist.py`, ... | Phase 1 checklist pipeline (unchanged) |
| `app.py` | Streamlit dashboard (unchanged) |

## Reproducing the submitted paper exactly

```bash
python3 src/prepare_bhc_benchmark.py --input data/raw/mimic-iv-bhc.csv --output data/processed/bhc_benchmark_100.json --n-cases 100 --seed 42
python3 src/generate_summaries.py --cases data/processed/bhc_benchmark_100.json --model llama3.2:3b --output data/outputs/bhc_llama32_3b.json --resume
python3 src/generate_summaries.py --cases data/processed/bhc_benchmark_100.json --model medgemma:4b --output data/outputs/bhc_medgemma_4b.json --resume
python3 src/generate_summaries.py --cases data/processed/bhc_benchmark_100.json --model llama3.2:3b --length-condition w100_140 --output data/outputs/bhc_length100_140_llama32_3b.json --resume
python3 src/generate_summaries.py --cases data/processed/bhc_benchmark_100.json --model medgemma:4b --length-condition w100_140 --output data/outputs/bhc_length100_140_medgemma_4b.json --resume
python3 src/evaluate_bhc.py --outputs data/outputs/bhc_llama32_3b.json data/outputs/bhc_medgemma_4b.json --out results/bhc_evaluation.json
python3 src/audit_reference_content.py
```

The default prompt, options (temperature 0, seed 42, num_ctx 8192, num_predict 1024),
sample and metrics are identical to the submitted version. Outputs can still differ
if the Ollama version or the model files have changed since; the recorded digests
make this checkable.

## What the metrics do and do not measure

BLEU, ROUGE and BERTScore measure similarity to the clinician-written reference,
not correctness. `factuality.py` is an automatic screen for unsupported or
contradicted statements and must be validated against the clinician review;
it is not a replacement for it.
