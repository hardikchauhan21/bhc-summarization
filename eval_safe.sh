#!/usr/bin/env bash
# Score one experiment without touching the generated summaries.
#   bash eval_safe.sh E1_baseline
#   bash eval_safe.sh E2_w100_140
# Run it inside the Python 3.11 environment (conda activate bhc311).
set -euo pipefail
cd "$(dirname "$0")"
NAME=${1:?usage: bash eval_safe.sh EXPERIMENT_NAME}
CASES=data/processed/bhc_benchmark_500.json
OUT=data/outputs/revised
RES=results/revised
NLI=${NLI:-MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli}

# Avoid the thread/OpenMP clashes that crash torch on macOS conda installs.
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 KMP_DUPLICATE_LIB_OK=TRUE PYTORCH_ENABLE_MPS_FALLBACK=1

mkdir -p "$RES"
FILES=("$OUT/${NAME}__"*.json)
echo "Scoring ${#FILES[@]} files for $NAME"

[ -f "$RES/${NAME}_eval.json" ] || python src/evaluate_bhc.py --outputs "${FILES[@]}" --cases "$CASES" \
    --bert-model distilbert-base-uncased roberta-large emilyalsentzer/Bio_ClinicalBERT --batch-size 8 \
    --out "$RES/${NAME}_eval.json"
[ -f "$RES/${NAME}_faithfulness.json" ] || python src/factuality.py faithfulness --cases "$CASES" \
    --outputs "${FILES[@]}" --nli-model "$NLI" --out "$RES/${NAME}_faithfulness.json"
[ -f "$RES/${NAME}_semantic_coverage.json" ] || python src/factuality.py coverage \
    --outputs "${FILES[@]}" --nli-model "$NLI" --out "$RES/${NAME}_semantic_coverage.json"
python src/audit_reference_content.py --run "$NAME" "$RES/${NAME}_eval.json" "${FILES[@]}" --out "$RES/${NAME}_audit.json"
python src/stats.py --eval "$RES/${NAME}_eval.json" --faithfulness "$RES/${NAME}_faithfulness.json" \
    --audit "$RES/${NAME}_audit.json" --semantic-coverage "$RES/${NAME}_semantic_coverage.json" \
    --pair medgemma:4b gemma3:4b --pair llama3.2:3b medgemma:4b --pair llama3.2:3b gemma3:4b \
    --out "$RES/${NAME}_stats.json"
python src/stats.py --eval "$RES/${NAME}_eval.json" --faithfulness "$RES/${NAME}_faithfulness.json" \
    --pair medgemma:4b gemma3:4b --pair llama3.2:3b medgemma:4b --max-rank 100 \
    --out "$RES/${NAME}_stats_original100.json"
echo "Done. Results in $RES/${NAME}_stats.md"
