# score_one.py
# Purpose: Score ONE reply through the cloud Qwen judge without `python -c` quoting pain.
# Why a file: PowerShell wraps long quoted one-liners and breaks the string
#   (your SyntaxError came from 'Wetin be...' wrapping mid-sentence).
# What it does: scores the assistant's gold reply for frozen case 001,
#   prints the 5 dimension scores + comment.

import json  # Read the frozen case + pretty-print the judge's scores.
import os  # Check HF_TOKEN is set before spending a cloud call.
import sys  # Lets this file import llm_judge from the same folder.
from pathlib import Path  # Locates the frozen set from the repo root.

sys.path.insert(0, str(Path(__file__).resolve().parent))

from llm_judge import load_frozen_cases, score_candidate

# Which frozen case to demo. 001 = late rice/tomatoes order, your first seed.
CASE_ID = "pidgin_support_001"


def main():
    # Step 1: fail fast if the secret is missing (saves a confusing 401 later).
    if not os.environ.get("HF_TOKEN"):
        raise SystemExit("Set HF_TOKEN first: $env:HF_TOKEN='hf_...'")

    # Step 2: pull the user request + gold assistant reply from the frozen set.
    cases = {c["id"]: c for c in load_frozen_cases()}
    case = cases[CASE_ID]
    user_text = case["messages"][1]["content"]
    gold_reply = case["messages"][2]["content"]

    # Step 3: one cloud call, then print the parsed 1-5 scores.
    print(f"User: {user_text}")
    print(f"Reply: {gold_reply}")
    result = score_candidate(user_text, gold_reply)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
