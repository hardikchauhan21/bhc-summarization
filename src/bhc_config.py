"""Shared configuration for the revised BHC experiments.

Everything that defines an experimental condition lives here so that the
paper's Methods section, the generation script and the evaluation scripts
cannot drift apart. Each condition is written into every output file.

Review points addressed here: 1/11 (Gemma 3 4B control), 12 (extra medical
model), 10 (length conditions), 13 (prompt variants), 14 (decoding).
"""

from __future__ import annotations

from typing import Any

# ---------------------------------------------------------------------------
# Models (review points 1, 11, 12)
# ---------------------------------------------------------------------------
# Ollama tags. Check the exact tags with `ollama list` and record the digest
# that `generate_summaries.py` writes into each output file.
#   gemma3:4b vs medgemma:4b is the controlled comparison: same Gemma 3
#   architecture, same tokenizer and size, differing in medical adaptation.
#   Pull both at the SAME quantisation (e.g. both Q4_K_M) - the script
#   records each model's quantisation level so this can be checked.
MODELS: dict[str, dict[str, str]] = {
    "llama3.2:3b": {"label": "Llama 3.2 3B", "family": "llama", "domain": "general"},
    "gemma3:4b": {"label": "Gemma 3 4B", "family": "gemma3", "domain": "general"},
    "medgemma:4b": {"label": "MedGemma 4B", "family": "gemma3", "domain": "medical"},
    # Optional second medical model (review point 12). Needs ~6 GB RAM at Q4_K_M.
    "hf.co/mradermacher/Llama3-Med42-8B-GGUF:Q4_K_M": {
        "label": "Med42 8B", "family": "llama", "domain": "medical"},
}

# The controlled comparison that answers "does medical adaptation help?".
PRIMARY_CONTRAST = ("medgemma:4b", "gemma3:4b")


def model_label(model_id: str) -> str:
    tag = model_id.removeprefix("ollama:")
    return MODELS.get(tag, {}).get("label", tag)


# ---------------------------------------------------------------------------
# Prompt variants (review point 13)
# ---------------------------------------------------------------------------
# "baseline" is byte-for-byte the prompt used for the submitted paper (E1), so
# previously reported results remain reproducible.
BASELINE = """You are writing a Brief Hospital Course for a discharge summary.
Using only information explicitly stated in the source note, write one concise,
clinically coherent paragraph describing the admission reason, major hospital
events/treatments, important clinical changes, and discharge plan when stated.
Do not add diagnoses, medicines, results, dates, or reasoning not supported by
the source. Do not use headings, bullet lists, or meta-commentary."""

PROMPTS: dict[str, str] = {
    "baseline": BASELINE,
    "minimal": "Write the Brief Hospital Course for this discharge summary as one paragraph.",
    "structured": """You are an experienced hospital physician writing the Brief Hospital Course
section of a discharge summary. Using only the source note, write one paragraph
that covers, in this order: (1) reason for admission and working diagnosis;
(2) key investigations and their results; (3) treatments and procedures and the
patient's response; (4) complications or changes in condition; (5) discharge
medications that were started, stopped or changed; (6) disposition, follow-up
appointments and results still pending. Do not use headings or bullet lists.""",
    "checklist": BASELINE + """

Before finishing, check that the paragraph mentions, when stated in the note:
the principal diagnosis; medications started, stopped or changed (with doses);
allergies; procedures; results still pending; follow-up appointments and the
discharge plan. Omit any item that is not in the note.""",
    "anti_hallucination": BASELINE + """

Accuracy matters more than completeness. Every diagnosis, medication, dose,
test result, date and plan you mention must appear in the source note. If you
are unsure whether something is stated, leave it out. Never guess doses.""",
    # few_shot uses BASELINE plus worked examples taken from cases that are NOT
    # in the evaluation sample (see prepare_bhc_benchmark.py --few-shot-pool).
    "few_shot": BASELINE,
}


# ---------------------------------------------------------------------------
# Length conditions (review points 9, 10)
# ---------------------------------------------------------------------------
# fixed ranges compare completeness against conciseness; "adaptive" asks for
# a length predicted from the INPUT length only (never the reference length),
# using a regression fitted on cases outside the evaluation sample.
LENGTH_CONDITIONS: dict[str, tuple[int, int] | None] = {
    "unconstrained": None,
    "w75_100": (75, 100),
    "w100_140": (100, 140),   # E2 in the submitted paper
    "w100_150": (100, 150),
    "w150_200": (150, 200),
    "adaptive": None,          # computed per case
}


def length_instruction(min_words: int, max_words: int) -> str:
    # Same wording as the submitted paper's E2 so E2 stays reproducible.
    return (
        f"Write between {min_words} and {max_words} words. Aim near the middle of "
        "that range. Prioritize supported clinical content; never invent facts merely "
        "to reach the requested length."
    )


# ---------------------------------------------------------------------------
# Decoding (review point 14)
# ---------------------------------------------------------------------------
# Ollama has no beam search, so the alternatives are greedy and sampling.
# Sampled conditions should be run with several seeds (e.g. 42, 43, 44) and
# the per-case scores averaged over seeds before paired testing.
DECODING: dict[str, dict[str, Any]] = {
    # Exactly the original options, so the submitted results are reproducible.
    "greedy": {"temperature": 0},
    "low_temp": {"temperature": 0.3, "top_p": 0.9, "top_k": 40},
}

BASE_OPTIONS: dict[str, Any] = {
    "num_ctx": 8192,
    "num_predict": 1024,
}
