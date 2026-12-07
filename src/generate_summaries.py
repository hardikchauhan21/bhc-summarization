#!/usr/bin/env python3
"""Generate BHC summaries locally with Ollama under controlled conditions.

Changes from the submitted version:
  * Prompt variants (review 13), length conditions incl. adaptive (9, 10),
    greedy vs low-temperature sampling (14) - all defined in bhc_config.py.
    `--prompt-variant baseline --length-condition unconstrained --decoding greedy`
    sends exactly the same request as the original E1 run, and
    `--length-condition w100_140` exactly the original E2 run.
  * Hierarchical (chunk -> merge) summarisation for inputs too long for the
    context window (review 5).
  * Records the Ollama version, model digest, parameter size and quantisation
    level in every output file (reviews 11, 20) so "identical quantisation"
    can be demonstrated rather than asserted.
  * Flags silent context truncation and outputs cut off by num_predict.
    Ollama truncates over-long prompts WITHOUT an error, so this matters.
  * --resume refuses to mix runs made with different settings.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from bhc_config import (BASE_OPTIONS, DECODING, LENGTH_CONDITIONS, PROMPTS,
                        length_instruction)

OLLAMA_URL = "http://127.0.0.1:11434"
CHARS_PER_TOKEN = 4.0  # conservative estimate used only for chunk sizing

CHUNK_PROMPT = """You are reading one part of a hospital discharge note.
List, as short factual lines, every clinically relevant item stated in THIS part:
reason for admission, diagnoses, investigations and results, treatments and
procedures, complications, medications started/stopped/changed (with doses),
allergies, pending results, follow-up and discharge plans. Copy names, doses and
values exactly. Do not add anything that is not written in this part."""


# ---------------------------------------------------------------------------
# Ollama helpers
# ---------------------------------------------------------------------------
def _post(path: str, payload: dict[str, Any], timeout: int = 900) -> dict[str, Any]:
    request = urllib.request.Request(
        f"{OLLAMA_URL}{path}", data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        raise RuntimeError(error.read().decode("utf-8", errors="replace")) from error
    except (OSError, TimeoutError) as error:
        raise RuntimeError(f"Cannot reach Ollama at {OLLAMA_URL}.") from error


def _get(path: str) -> dict[str, Any]:
    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}{path}", timeout=30) as response:
            return json.loads(response.read().decode("utf-8"))
    except Exception:  # noqa: BLE001 - provenance is best effort
        return {}


def model_provenance(model: str) -> dict[str, Any]:
    """Exact model identity for the Methods section / reproducibility appendix."""
    show = _post("/api/show", {"model": model}, timeout=60)
    details = show.get("details", {})
    tags = {m.get("name"): m for m in _get("/api/tags").get("models", [])}
    tag = tags.get(model) or tags.get(f"{model}:latest") or {}
    return {
        "ollama_version": _get("/api/version").get("version"),
        "model_tag": model,
        "digest": tag.get("digest"),
        "family": details.get("family"),
        "parameter_size": details.get("parameter_size"),
        "quantization_level": details.get("quantization_level"),
        "format": details.get("format"),
        "template_sha256": hashlib.sha256(show.get("template", "").encode()).hexdigest(),
    }


def chat(model: str, system_prompt: str, user_content: str, options: dict[str, Any],
         few_shot: list[dict[str, str]] | None = None) -> dict[str, Any]:
    messages = [{"role": "system", "content": system_prompt}]
    for example in few_shot or []:
        messages.append({"role": "user", "content": f"SOURCE DISCHARGE NOTE:\n{example['source_note']}"})
        messages.append({"role": "assistant", "content": example["reference_summary"]})
    messages.append({"role": "user", "content": user_content})
    body = _post("/api/chat", {"model": model, "stream": False, "messages": messages, "options": options})
    text = body.get("message", {}).get("content", "").strip()
    if not text:
        raise RuntimeError(f"Ollama returned an empty response: {body}")
    prompt_tokens = body.get("prompt_eval_count")
    return {
        "text": text,
        "prompt_tokens": prompt_tokens,
        "output_tokens": body.get("eval_count"),
        "done_reason": body.get("done_reason"),
        # If the prompt fills the context, Ollama has silently dropped text.
        "context_truncated": bool(prompt_tokens and prompt_tokens >= options["num_ctx"] - 8),
        "output_truncated": body.get("done_reason") == "length",
    }


# ---------------------------------------------------------------------------
# Long inputs: hierarchical summarisation (review 5)
# ---------------------------------------------------------------------------
def split_into_chunks(note: str, max_tokens: int) -> list[str]:
    """Split on blank lines / section headings, packing paragraphs up to max_tokens."""
    max_chars = int(max_tokens * CHARS_PER_TOKEN)
    paragraphs = [p for p in re.split(r"\n\s*\n", note) if p.strip()]
    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        while len(paragraph) > max_chars:  # a single huge paragraph
            chunks.append(paragraph[:max_chars])
            paragraph = paragraph[max_chars:]
        if current and len(current) + len(paragraph) + 2 > max_chars:
            chunks.append(current)
            current = ""
        current = f"{current}\n\n{paragraph}" if current else paragraph
    if current:
        chunks.append(current)
    return chunks


def summarise(note: str, model: str, system_prompt: str, options: dict[str, Any],
              strategy: str, chunk_tokens: int, few_shot: list[dict[str, str]] | None,
              input_tokens: int | None = None, single_pass_limit: int = 6500) -> dict[str, Any]:
    # Use the dataset's own token count when available, so every case that met
    # the original eligibility rule (<= 6,500 tokens) is still run single-pass,
    # exactly as in the submitted paper.
    tokens = input_tokens if input_tokens is not None else len(note) / CHARS_PER_TOKEN
    use_hierarchy = strategy == "hierarchical" or (strategy == "auto" and tokens > single_pass_limit)
    if not use_hierarchy:
        result = chat(model, system_prompt, f"SOURCE DISCHARGE NOTE:\n{note}", options, few_shot)
        return {**result, "strategy": "single_pass", "n_chunks": 1}

    chunk_options = {**options, "num_predict": 512}
    notes: list[str] = []
    flags = {"context_truncated": False, "output_truncated": False}
    for index, chunk in enumerate(split_into_chunks(note, chunk_tokens), start=1):
        part = chat(model, CHUNK_PROMPT, f"PART {index} OF THE NOTE:\n{chunk}", chunk_options)
        notes.append(f"[Part {index}]\n{part['text']}")
        flags["context_truncated"] |= part["context_truncated"]
    merged = "\n\n".join(notes)
    final = chat(model, system_prompt,
                 "EXTRACTED FACTS FROM THE SOURCE DISCHARGE NOTE (in order):\n" + merged,
                 options, few_shot)
    final["context_truncated"] |= flags["context_truncated"]
    return {**final, "strategy": "hierarchical", "n_chunks": len(notes), "chunk_notes": merged}


# ---------------------------------------------------------------------------
# Experimental condition
# ---------------------------------------------------------------------------
def adaptive_range(case: dict[str, Any], model: dict[str, float]) -> tuple[int, int]:
    """Target length predicted from INPUT length only (never the reference)."""
    predicted = model["intercept"] + model["slope"] * float(case["input_tokens"])
    predicted = max(60.0, min(400.0, predicted))
    return int(round(predicted * 0.8)), int(round(predicted * 1.2))


def build_system_prompt(variant: str, word_range: tuple[int, int] | None) -> str:
    prompt = PROMPTS[variant]
    if word_range is None:
        return prompt
    return f"{prompt}\n\n{length_instruction(*word_range)}"


def load_cases(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return (payload, payload["cases"]) if isinstance(payload, dict) else ({}, payload)


def save(path: Path, metadata: dict[str, Any], outputs: list[dict[str, Any]],
         generation_config: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps({"generation_config": generation_config,
                               "sampling": metadata.get("sampling"), "outputs": outputs}, indent=2) + "\n",
                   encoding="utf-8")
    tmp.replace(path)  # atomic: an interrupted write never corrupts the results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--model", required=True, help="Exact local Ollama model tag")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0, help="0 means every case")
    parser.add_argument("--resume", action="store_true", help="Skip case IDs already saved to output")
    parser.add_argument("--prompt-variant", choices=sorted(PROMPTS), default="baseline")
    parser.add_argument("--few-shot-file", type=Path, help="Examples file (required for few_shot)")
    parser.add_argument("--length-condition", choices=sorted(LENGTH_CONDITIONS), default="unconstrained")
    parser.add_argument("--min-words", type=int, help="(legacy) custom minimum length")
    parser.add_argument("--max-words", type=int, help="(legacy) custom maximum length")
    parser.add_argument("--decoding", choices=sorted(DECODING), default="greedy")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--long-strategy", choices=["auto", "single", "hierarchical"], default="auto",
                        help="auto = hierarchical only when the note would not fit the context")
    parser.add_argument("--chunk-tokens", type=int, default=3000)
    args = parser.parse_args()

    if (args.min_words is None) != (args.max_words is None):
        parser.error("Use --min-words and --max-words together.")
    if args.min_words is not None and (args.min_words <= 0 or args.min_words > args.max_words):
        parser.error("Require 0 < --min-words <= --max-words.")
    if args.prompt_variant == "few_shot" and not args.few_shot_file:
        parser.error("--prompt-variant few_shot needs --few-shot-file")

    metadata, cases = load_cases(args.cases)
    if args.limit:
        cases = cases[: args.limit]
    few_shot = None
    if args.prompt_variant == "few_shot":
        few_shot = json.loads(args.few_shot_file.read_text(encoding="utf-8"))["examples"]
        if not few_shot:
            raise ValueError(f"{args.few_shot_file} contains no examples.")
        overlap = {str(e["case_id"]) for e in few_shot} & {str(c["case_id"]) for c in cases}
        if overlap:
            raise ValueError(f"Few-shot examples overlap the evaluation cases: {sorted(overlap)}")

    length_model = metadata.get("adaptive_length_model")
    if args.length_condition == "adaptive" and not length_model:
        parser.error("adaptive length needs a cases file made by the new prepare_bhc_benchmark.py")
    fixed_range = (args.min_words, args.max_words) if args.min_words else LENGTH_CONDITIONS[args.length_condition]
    length_name = f"custom_{args.min_words}_{args.max_words}" if args.min_words else args.length_condition

    options = {**DECODING[args.decoding], "seed": args.seed, **BASE_OPTIONS}
    generation_config = {
        **options,
        "prompt_variant": args.prompt_variant,
        "length_condition": length_name,
        "decoding": args.decoding,
        "long_strategy": args.long_strategy,
        "chunk_tokens": args.chunk_tokens,
        "prompt_sha256": hashlib.sha256(PROMPTS[args.prompt_variant].encode()).hexdigest(),
        "few_shot_ids": [e["case_id"] for e in few_shot] if few_shot else None,
        # legacy keys kept so older analysis code keeps working
        "prompt_version": "bhc_baseline_v1" if (args.prompt_variant == "baseline" and fixed_range is None
                                                 and length_name == "unconstrained") else None,
        "min_words": fixed_range[0] if fixed_range else None,
        "max_words": fixed_range[1] if fixed_range else None,
        "provenance": model_provenance(args.model),
    }

    completed: list[dict[str, Any]] = []
    done_ids: set[str] = set()
    if args.resume and args.output.exists():
        old = json.loads(args.output.read_text(encoding="utf-8"))
        old_config = old.get("generation_config", {}) if isinstance(old, dict) else {}
        for key in ("temperature", "seed", "num_ctx", "num_predict", "prompt_variant", "length_condition", "decoding"):
            if key in old_config and old_config[key] != generation_config[key]:
                raise ValueError(f"--resume: existing file has {key}={old_config[key]!r}, "
                                 f"this run has {generation_config[key]!r}. Use a new --output.")
        if old_config.get("provenance", {}).get("digest") not in (None, generation_config["provenance"]["digest"]):
            print("WARNING: model digest changed since the earlier part of this run.")
        completed = old.get("outputs", old) if isinstance(old, dict) else old
        done_ids = {str(item["case_id"]) for item in completed}

    for number, case in enumerate(cases, start=1):
        case_id = str(case["case_id"])
        if case_id in done_ids:
            continue
        word_range = adaptive_range(case, length_model) if args.length_condition == "adaptive" and not args.min_words \
            else fixed_range
        print(f"Generating {number}/{len(cases)}: {case_id}", flush=True)
        result = summarise(case["source_note"], args.model, build_system_prompt(args.prompt_variant, word_range),
                           options, args.long_strategy, args.chunk_tokens, few_shot,
                           case.get("input_tokens"))
        if result["context_truncated"]:
            print(f"  WARNING: {case_id} filled the context window; input may have been truncated.")
        completed.append({
            "case_id": case_id,
            "model": f"ollama:{args.model}",
            "summary": result["text"],
            "reference_summary": case["reference_summary"],
            "input_tokens": case.get("input_tokens"),
            "target_tokens": case.get("target_tokens"),
            "input_stratum": case.get("input_stratum"),
            "sample_rank": case.get("sample_rank"),
            "requested_words": list(word_range) if word_range else None,
            "prompt_tokens": result["prompt_tokens"],
            "output_tokens": result["output_tokens"],
            "done_reason": result["done_reason"],
            "context_truncated": result["context_truncated"],
            "output_truncated": result["output_truncated"],
            "strategy": result["strategy"],
            "n_chunks": result["n_chunks"],
        })
        # Persist after every case so long local generations can be resumed safely.
        save(args.output, metadata, completed, generation_config)
    n_trunc = sum(1 for r in completed if r.get("context_truncated"))
    print(f"Saved {len(completed)} summaries to {args.output} ({n_trunc} flagged as context-truncated)")


if __name__ == "__main__":
    main()
