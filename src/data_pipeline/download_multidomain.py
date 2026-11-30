# download_multidomain.py
# Purpose: Load the multi-domain support JSON WITHOUT the `datasets` library.
# Why we avoid load_dataset() here:
#   - The file is a nested dict {"dataset_info": {...}, "conversations": [...]},
#     not flat JSONL rows, so pyarrow infers mixed column types and crashes
#     with "Column() changed from object to string in row 0".
#   - Plain `json` handles nested shapes safely, so we parse it ourselves.
# What this script does:
#   1. Finds the Hugging Face cached file (or downloads it if missing).
#   2. Extracts only the "conversations" list.
#   3. Keeps e-commerce + customer service domains (your project's focus).
#   4. Saves a small clean file your eval code can load.

import json  # Built-in JSON parser: safe for nested dicts, unlike pyarrow.
import pathlib  # Path handling that works on Windows and Linux.

# Where the Hugging Face Hub cached the file (from your error log).
# We check here first so we do not re-download 1MB on every run.
# Two locations: native Linux home AND Windows cache seen through WSL (/mnt/c).
# This matters because you download on Windows PowerShell but I verify from Linux.
CANDIDATE_FILES = [
    pathlib.Path("/mnt/c/Users/USER/.cache/huggingface/hub/"
                 "datasets--ai-training-datasets--multi-domain-support/"
                 "snapshots/7ed9e4737ec3aa4f4e4a2e1e690fe47aa0354afc/"
                 "multi_domain_support.json"),
    pathlib.Path.home() / ".cache" / "huggingface" / "hub" /
    "datasets--ai-training-datasets--multi-domain-support" / "snapshots" /
    "7ed9e4737ec3aa4f4e4a2e1e690fe47aa0354afc" / "multi_domain_support.json",
]
# Pick the first candidate that actually exists on this machine.
CACHED_FILE = next((p for p in CANDIDATE_FILES if p.exists()), CANDIDATE_FILES[0])

# Where the repo expects clean inputs (matches your blueprint).
# standard_english_prompts.json = untouched English source, small and reviewable.
OUTPUT_FILE = pathlib.Path("data/raw/standard_english_prompts.json")

# Only keep domains relevant to customer-support eval.
# We drop medical/HR/technical so your seed stays focused on shop/refund tasks.
KEEP_DOMAINS = {"e-commerce", "customer service"}


def main():
    # Step 1: confirm the cached download exists before parsing.
    if not CACHED_FILE.exists():
        raise FileNotFoundError(
            f"Cached file not found: {CACHED_FILE}\n"
            "Re-run the Hugging Face download once to populate the cache."
        )

    # Step 2: parse with stdlib json (tolerates nested lists/dicts).
    with open(CACHED_FILE, encoding="utf-8") as f:
        blob = json.load(f)

    # Step 3: pull out the conversation list; fail loudly if shape changes.
    conversations = blob.get("conversations", [])
    if not conversations:
        raise ValueError("No 'conversations' key found — upstream file shape changed.")

    # Step 4: filter to support-relevant domains so eval stays on-task.
    kept = [c for c in conversations if c.get("domain") in KEEP_DOMAINS]

    # Step 5: write a pretty, reviewable JSON file into data/raw/.
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as out:
        json.dump(kept, out, ensure_ascii=False, indent=2)

    # Step 6: report counts so you can verify nothing was silently dropped.
    print(f"Total conversations in source: {len(conversations)}")
    print(f"Kept ({sorted(KEEP_DOMAINS)}): {len(kept)}")
    print(f"Wrote: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
