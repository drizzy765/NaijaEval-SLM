# verify_llama.py
# Purpose: Confirm your Hugging Face login + Llama access works.
# Why a file and not `python -c`: PowerShell breaks long quoted
# one-liners (your SyntaxError came from a line-wrap inside the string).
# A file avoids all quoting problems.
# What it does: loads the Llama tokenizer and encodes one Pidgin sentence.

from transformers import AutoTokenizer  # Only needs the tokenizer files.

# Same model your fertility script was blocked on.
MODEL_ID = "meta-llama/Llama-3.2-3B-Instruct"

# Test sentence: short Pidgin, like your eval data.
TEXT = "Wetin dey happen with my order?"

# trust_remote_code not needed for Llama, but harmless to omit here.
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

# Encode without special tokens so you see pure text length.
n = len(tokenizer.encode(TEXT, add_special_tokens=False))
print(f"OK: Llama access works. Token count = {n}")
