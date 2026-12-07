#!/usr/bin/env bash
# Full revised experiment grid. Every step is resumable: re-running skips
# finished cases. Edit the arrays to run a subset first (e.g. N=100 to check).
#
#   bash run_experiments.sh prepare     # sample cases (500 + 100 over-length)
#   bash run_experiments.sh generate    # all generation runs (long: hours)
#   bash run_experiments.sh evaluate    # metrics, factuality, stats
#   bash run_experiments.sh review      # clinician workbooks + checklist CSV
#   bash run_experiments.sh run NAME [options]   # one generation experiment
#   bash run_experiments.sh eval NAME            # evaluate one experiment
#   bash run_experiments.sh e2vse1               # effect of the length instruction
set -euo pipefail
cd "$(dirname "$0")"

RAW=${RAW:-data/raw/mimic-iv-bhc.csv}
N=${N:-500}
CASES=data/processed/bhc_benchmark_${N}.json
LONG=data/processed/bhc_long_inputs_100.json
FEWSHOT=data/processed/few_shot_examples.json
OUT=data/outputs/revised
RES=results/revised

# Primary models. gemma3:4b vs medgemma:4b is the controlled contrast.
MODELS=(llama3.2:3b gemma3:4b medgemma:4b)
# Uncomment to add the second medical model (review point 12):
# MODELS+=("hf.co/mradermacher/Llama3-Med42-8B-GGUF:Q4_K_M")

slug() { echo "$1" | tr ':/.' '___' ; }

prepare() {
  python3 src/prepare_bhc_benchmark.py --input "$RAW" --output "$CASES" --n-cases "$N" --seed 42 \
      --long-output "$LONG" --n-long 100 --few-shot-output "$FEWSHOT"
}

gen() {  # gen NAME CASES_FILE extra args...
  local name=$1 cases=$2; shift 2
  for m in "${MODELS[@]}"; do
    python3 src/generate_summaries.py --cases "$cases" --model "$m" \
        --output "$OUT/${name}__$(slug "$m").json" --resume "$@"
  done
}

generate() {
  # E1 / E2 exactly as in the paper, on the larger sample (first 100 = paper cases).
  gen E1_baseline "$CASES"
  gen E2_w100_140 "$CASES" --length-condition w100_140
  # Length conditions (review 9, 10)
  for L in w75_100 w150_200 adaptive; do gen "LEN_${L}" "$CASES" --length-condition "$L"; done
  # Prompt robustness (review 13) - on the first 200 cases to save time
  for P in minimal structured checklist anti_hallucination; do
    gen "PROMPT_${P}" "$CASES" --prompt-variant "$P" --limit 200
  done
  gen PROMPT_few_shot "$CASES" --prompt-variant few_shot --few-shot-file "$FEWSHOT" --limit 200
  # Decoding (review 14): low-temperature sampling, 3 seeds, first 200 cases
  for S in 42 43 44; do gen "DEC_low_temp_s${S}" "$CASES" --decoding low_temp --seed "$S" --limit 200; done
  # Long inputs excluded by the original filter (review 5): hierarchical strategy
  gen LONG_hierarchical "$LONG" --long-strategy hierarchical
}

evaluate_one() {  # evaluate_one NAME CASES_FILE
  local name=$1 cases=$2
  shopt -s nullglob
  local files=("$OUT/${name}__"*.json)
  shopt -u nullglob
  if [ ${#files[@]} -eq 0 ]; then echo "Skipping $name (no outputs yet)"; return 0; fi
  mkdir -p "$RES"
  python3 src/evaluate_bhc.py --outputs "${files[@]}" --cases "$cases" \
      --bert-model distilbert-base-uncased roberta-large emilyalsentzer/Bio_ClinicalBERT \
      --out "$RES/${name}_eval.json"
  python3 src/factuality.py faithfulness --cases "$cases" --outputs "${files[@]}" --out "$RES/${name}_faithfulness.json"
  python3 src/factuality.py coverage --outputs "${files[@]}" --out "$RES/${name}_semantic_coverage.json"
  python3 src/audit_reference_content.py --run "$name" "$RES/${name}_eval.json" "${files[@]}" --out "$RES/${name}_audit.json"
  python3 src/stats.py --eval "$RES/${name}_eval.json" --faithfulness "$RES/${name}_faithfulness.json" \
      --audit "$RES/${name}_audit.json" --semantic-coverage "$RES/${name}_semantic_coverage.json" \
      --pair medgemma:4b gemma3:4b --pair llama3.2:3b medgemma:4b --pair llama3.2:3b gemma3:4b \
      --out "$RES/${name}_stats.json"
}

evaluate() {
  mkdir -p "$RES"
  evaluate_one E1_baseline "$CASES"
  evaluate_one E2_w100_140 "$CASES"
  for L in w75_100 w150_200 adaptive; do evaluate_one "LEN_${L}" "$CASES"; done
  for P in minimal structured checklist anti_hallucination few_shot; do evaluate_one "PROMPT_${P}" "$CASES"; done
  for S in 42 43 44; do evaluate_one "DEC_low_temp_s${S}" "$CASES"; done
  evaluate_one LONG_hierarchical "$LONG"
}

review() {
  python3 src/clinician_review.py export-summaries --cases "$CASES" \
      --outputs "$OUT"/E1_baseline__*.json --n 50 --raters 2 --out-dir results/clinician_review
  if [ -f data/processed/annotated_cases.json ]; then
    python3 src/clinician_review.py export-checklist --annotated data/processed/annotated_cases.json \
        --out results/clinician_review/phase1_checklist_for_validation.csv
  fi
}

case "${1:-}" in
  prepare|generate|evaluate|review) "$1" ;;
  # One experiment at a time, e.g.:
  #   bash run_experiments.sh run E1_baseline
  #   bash run_experiments.sh run E2_w100_140 --length-condition w100_140
  #   bash run_experiments.sh eval E1_baseline
  run) name=$2; shift 2; gen "$name" "$CASES" "$@" ;;
  eval) evaluate_one "$2" "$CASES" ;;
  # E2 (100-140 words) minus E1 (no length instruction), for each model:
  e2vse1)
    pairs=(); for m in "${MODELS[@]}"; do pairs+=(--pair "E2|$m" "E1|$m"); done
    python3 src/stats.py --eval-as E1 "$RES/E1_baseline_eval.json" --eval-as E2 "$RES/E2_w100_140_eval.json" \
        --metrics rouge1_f1 rouge2_f1 rougeL_f1 bleu bertscore_f1 rouge1_length_normalised summary_words \
        "${pairs[@]}" --out "$RES/E2_vs_E1_stats.json" ;;
  *) sed -n '2,12p' "$0"; exit 1 ;;
esac
