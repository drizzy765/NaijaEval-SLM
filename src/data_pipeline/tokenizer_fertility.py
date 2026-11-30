# tokenizer_fertility.py
# Purpose: Measure how "expensive" Pidgin vs English is for each SLM tokenizer.
# Key idea (fertility): tokens per word = token_count / word_count.
#   - High fertility = tokenizer splits words into many pieces.
#   - More pieces = longer sequences = slower + costlier inference.
# Why this matters for NaijaEval:
#   - Qwen has 151k vocab, Llama 128k: bigger vocab often handles Pidgin better.
#   - If Pidgin fertility is 1.8x English, your vLLM latency budget must allow it.
# What this script does:
#   1. Loads the 4 project tokenizers (tokenizer files only, NOT full models).
#   2. Samples N texts from pidgin_prompts.json and standard_english_prompts.json.
#   3. Computes fertility per text, then mean per dataset per model.
#   4. Prints a table and saves data/processed/tokenizer_fertility.json.

import json  # Reading raw inputs and writing the results file.
import pathlib  # Repo-relative paths that work on Windows and Linux.
from statistics import mean  # Simple average for the final report.

# Tokenizer loading needs Hugging Face transformers (only tokenizer files).
from transformers import AutoTokenizer

# Your 4 project models from docs/compute_and_models_guide.md.
# We load tokenizers only: kilobytes of download, no GPU needed.
MODELS = {
    "qwen2.5-3b": "Qwen/Qwen2.5-3B-Instruct",
    "llama3.2-3b": "meta-llama/Llama-3.2-3B-Instruct",
    "deepseek-r1-distill-1.5b": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    "phi3.5-mini": "microsoft/Phi-3.5-mini-instruct",
}

# Inputs from your earlier download steps (Layer 1 + Layer 2).
PIDGIN_FILE = pathlib.Path("data/raw/pidgin_prompts.json")
ENGLISH_FILE = pathlib.Path("data/raw/standard_english_prompts.json")

# Output for dashboards and later eval reports.
OUTPUT_FILE = pathlib.Path("data/processed/tokenizer_fertility.json")

# Sample size per dataset: large enough to be stable, small enough to run fast.
# 500 keeps this under a minute on CPU while still representing the distribution.
SAMPLE_N = 500


def fertility(text, tokenizer):
    # Fertility = tokens / whitespace-separated words.
    # Words split on whitespace: simple, language-agnostic, reproducible.
    words = text.split()
    if not words:
        return 0.0
    # add_special_tokens=False: count only real text, not BOS/EOS markers.
    n_tokens = len(tokenizer.encode(text, add_special_tokens=False))
    return n_tokens / len(words)


def load_texts(path, key):
    # Load a sample of raw strings from a JSON file.
    # key="text" for Pidgin rows; key="dialogue" needs flattening for English.
    blob = json.load(open(path, encoding="utf-8"))
    texts = []
    if key == "text":
        # Pidgin file is a list of {"text": ..., "label": ...}.
        texts = [r["text"] for r in blob if r.get("text")]
    else:
        # English file is conversations with a "dialogue" turn list.
        # We join turns into one string so fertility reflects a full case.
        for conv in blob:
            turns = conv.get("dialogue", [])
            joined = " ".join(t.get("text", "") for t in turns if t.get("text"))
            if joined.strip():
                texts.append(joined)
    return texts[:SAMPLE_N]


def main():
    # Step 1: load samples from both datasets you downloaded.
    pidgin_texts = load_texts(PIDGIN_FILE, "text")
    english_texts = load_texts(ENGLISH_FILE, "dialogue")
    print(f"Pidgin samples: {len(pidgin_texts)}, English samples: {len(english_texts)}")

    # Step 2: score every tokenizer on both samples.
    # Each model is wrapped in try/except so one gated repo (e.g. Llama
    # needs HF approval) cannot kill the whole run. Failures are recorded
    # in the output JSON with an "error" field instead of crashing.
    results = {}
    for short_name, hf_id in MODELS.items():
        try:
            # trust_remote_code=True needed for Qwen/Phi custom tokenizer code.
            tok = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=True)
        except Exception as e:
            # Gated or network failure: record it and move to next model.
            print(f"{short_name}: SKIPPED ({type(e).__name__}: {str(e)[:150]})")
            results[short_name] = {"hf_id": hf_id, "error": f"{type(e).__name__}: {str(e)[:300]}"}
            continue
        p_scores = [fertility(t, tok) for t in pidgin_texts]
        e_scores = [fertility(t, tok) for t in english_texts]
        results[short_name] = {
            "hf_id": hf_id,
            "pidgin_mean_fertility": round(mean(p_scores), 3),
            "english_mean_fertility": round(mean(e_scores), 3),
            "pidgin_over_english_ratio": round(mean(p_scores) / mean(e_scores), 3),
            "n_pidgin": len(p_scores),
            "n_english": len(e_scores),
        }
        # Immediate console feedback per model so a slow download is visible.
        print(f"{short_name}: pidgin={results[short_name]['pidgin_mean_fertility']} "
              f"english={results[short_name]['english_mean_fertility']} "
              f"ratio={results[short_name]['pidgin_over_english_ratio']}")

    # Step 3: save machine-readable results for dashboards and reports.
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as out:
        json.dump(results, out, indent=2)
    print(f"Wrote: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
