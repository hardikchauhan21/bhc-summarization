# How to run the revised experiments on your Mac (500 cases)

A note first: **nothing here trains a model.** The study is zero-shot: the
models are used exactly as downloaded, and the code only (1) asks each model to
write a BHC for each case and (2) scores those BHCs. "Running the experiment"
means generating summaries and then evaluating them.

---

## Step 0. Put the new code into your project (once)

Use your latest project folder (the one on Google Drive, dated 22 Nov). On your
Mac, copy it to `~/Downloads/nlp_v2` (or anywhere), then:

```bash
cd ~/Downloads/nlp_v2
unzip -o ~/Downloads/nlp/revised_code.zip -d .
```

This replaces 4 files in `src/` and adds the new ones, `run_experiments.sh`,
`README.md`, `CHANGES.md` and `requirements.txt`. Your other files stay.

Check the data file is in place:

```bash
ls -lh data/raw/mimic-iv-bhc.csv
```

## Step 1. Python environment (once)

```bash
cd ~/Downloads/nlp_v2
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Every time you open a new Terminal later, run `cd ~/Downloads/nlp_v2 && source .venv/bin/activate` first.

## Step 2. Ollama and the models (once)

Install Ollama from https://ollama.com/download if it is not already installed, open it,
then:

```bash
ollama pull llama3.2:3b
ollama pull gemma3:4b
ollama pull medgemma:4b        # use the same MedGemma tag you used for the paper
ollama list                    # all three should appear
```

If your MedGemma tag has a different name, change `medgemma:4b` in
`src/bhc_config.py` and `run_experiments.sh` to match.

## Step 3. Quick test with 10 cases (about 10 minutes)

```bash
N=100 bash run_experiments.sh prepare
python3 src/generate_summaries.py --cases data/processed/bhc_benchmark_100.json \
    --model gemma3:4b --output data/outputs/test_gemma.json --limit 10
```

Open `data/outputs/test_gemma.json` and check that the summaries look sensible and
that `"quantization_level"` is the same for Gemma 3 and MedGemma (run the same
command with `--model medgemma:4b --output data/outputs/test_medgemma.json`).

## Step 4. Make the 500-case sample

```bash
bash run_experiments.sh prepare
```

This creates `data/processed/bhc_benchmark_500.json` (the first 100 cases are the
paper's 100), `bhc_long_inputs_100.json` and `few_shot_examples.json`.

## Step 5. Generate summaries

Each case takes roughly 15-60 seconds per model on an Apple Silicon laptop, so
**500 cases x 3 models is about 6-20 hours per experiment**. Run the most
important experiments first, one at a time. Keep the Mac awake and plugged in:
prefix commands with `caffeinate -i`. If it stops, run the same command again
and it continues where it left off.

Priority order:

```bash
# 1. E1, all 3 models (needed for Gemma vs MedGemma, the teacher's main point)
caffeinate -i bash run_experiments.sh run E1_baseline

# 2. E2, the paper's 100-140 word condition
caffeinate -i bash run_experiments.sh run E2_w100_140 --length-condition w100_140

# 3. Length conditions (teacher's point 10)
caffeinate -i bash run_experiments.sh run LEN_adaptive --length-condition adaptive
caffeinate -i bash run_experiments.sh run LEN_w75_100 --length-condition w75_100
caffeinate -i bash run_experiments.sh run LEN_w150_200 --length-condition w150_200

# 4. Prompt variants on the first 200 cases (teacher's point 13)
for P in minimal structured checklist anti_hallucination; do
  caffeinate -i bash run_experiments.sh run PROMPT_$P --prompt-variant $P --limit 200
done
caffeinate -i bash run_experiments.sh run PROMPT_few_shot --prompt-variant few_shot \
    --few-shot-file data/processed/few_shot_examples.json --limit 200

# 5. Long admissions excluded from the paper (teacher's point 5)
caffeinate -i python3 src/generate_summaries.py --cases data/processed/bhc_long_inputs_100.json \
    --model gemma3:4b --long-strategy hierarchical --resume \
    --output data/outputs/revised/LONG_hierarchical__gemma3_4b.json
#    (repeat with --model llama3.2:3b and --model medgemma:4b, changing the output name)
```

Or run the whole grid in one go (several days): `caffeinate -i bash run_experiments.sh generate`

Summaries are saved to `data/outputs/revised/`, one file per experiment and model.

## Step 6. Evaluate

After an experiment has finished for all models:

```bash
bash run_experiments.sh eval E1_baseline
bash run_experiments.sh eval E2_w100_140
# ...same for every experiment you ran
```

The first evaluation downloads the BERTScore and NLI models from Hugging Face
(a few GB, once). On a laptop the factuality check takes roughly 30-60 minutes
per experiment with 500 cases x 3 models. If it is too slow, use the smaller
NLI model: add `--nli-model MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` to the
two `factuality.py` lines in `run_experiments.sh`.

## Step 7. Where the results are

Everything is in `results/revised/`. For each experiment NAME:

| File | What it contains | Use in the paper |
|---|---|---|
| `NAME_stats.md` | Readable tables: every paired comparison (MedGemma vs Gemma 3, Llama vs MedGemma, Llama vs Gemma 3) with mean difference, 95% CI, Holm p, effect sizes, coverage differences, length-matched results | Main results tables |
| `NAME_stats.json` | Same, plus results by input-length stratum and Spearman correlations with length | Length analysis, short/medium/long |
| `NAME_eval.json` | Mean ROUGE, BLEU, BERTScore (3 encoders), length-normalised ROUGE, lengths | Table IV equivalent |
| `NAME_faithfulness.json` | % supported / unsupported / contradicted sentences, unsupported medicines and doses | New factuality table |
| `NAME_audit.md` | Reference-sentence coverage by category (same method as the paper) | Table VII equivalent |
| `NAME_semantic_coverage.json` | The same table using meaning, not exact words | Next to Table VII |

To get the original 100-case numbers again for comparison, the `sample_rank`
field marks them (rank 0-99).

## Step 8. Clinician review

```bash
bash run_experiments.sh review
```

Send `results/clinician_review/rater_1.xlsx` and `rater_2.xlsx` to two clinicians
(**never** send `UNBLINDING_KEY_do_not_send_to_raters.csv`) and
`phase1_checklist_for_validation.csv` to one clinician. When they send them back:

```bash
python3 src/clinician_review.py analyze \
    --key results/clinician_review/UNBLINDING_KEY_do_not_send_to_raters.csv \
    --raters results/clinician_review/rater_1.xlsx results/clinician_review/rater_2.xlsx \
    --pair medgemma:4b gemma3:4b --pair llama3.2:3b medgemma:4b \
    --out results/clinician_review/analysis.json
```

## Before you submit

```bash
pip freeze > results/revised/pip_freeze.txt
ollama --version > results/revised/ollama_version.txt
```

Publish the code (not the data) on GitHub, as the teacher asked in point 20.

## If something goes wrong

- `Cannot reach Ollama`: open the Ollama app, or run `ollama serve` in another Terminal.
- `WARNING ... filled the context window`: that case's note was too long for the
  model; it is flagged in the output (`context_truncated`). Report how many.
- Out of memory or very slow: close other apps. Run one model at a time by
  editing the `MODELS=(...)` line in `run_experiments.sh`.
- `--resume: existing file has ...`: you changed a setting; use a new output name.
