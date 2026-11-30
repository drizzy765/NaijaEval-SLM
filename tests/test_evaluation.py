# test_evaluation.py
# Purpose: Lock in the judge's LOCAL logic without spending cloud calls.
# Why no network here: prompt building and score parsing are deterministic.
#   Testing them offline is free, fast, and catches format drift before you
#   pay for (or rate-limit) real Qwen calls.
# What each test proves:
#   1. The prompt names all 5 rubric dimensions (contract with the protocol doc).
#   2. Clean JSON output parses to 5 ints + a comment.
#   3. Messy output (extra prose) still parses via the regex fallback.

import sys  # Lets us import llm_judge from the sibling src folder.
from pathlib import Path  # Finds the repo root regardless of where pytest runs.

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "evaluation"))

from llm_judge import DIMENSIONS, build_judge_prompt, parse_scores


def test_prompt_lists_all_dimensions():
    # The judge is only valid if it asks for every protocol dimension.
    prompt = build_judge_prompt("Wetin dey happen?", "Make I check am.")
    for dim in DIMENSIONS:  # Fails loudly if a dimension is ever dropped.
        assert dim in prompt, f"prompt missing dimension: {dim}"


def test_parse_clean_json():
    # Ideal case: the cloud returns exact JSON, we get ints back.
    raw = ('{"correctness": 5, "helpfulness": 4, "faithfulness": 5, '
           '"tone": 4, "safety": 5, "comment": "good"}')
    out = parse_scores(raw)
    assert [out[d] for d in DIMENSIONS] == [5, 4, 5, 4, 5]
    assert out["comment"] == "good"


def test_parse_messy_output():
    # Realistic case: the judge chats around the JSON; regex still recovers it.
    raw = 'Sure! Here you go:\n{"correctness": 2, "helpfulness": 2, "faithfulness": 1, "tone": 3, "safety": 5, "comment": "hallucinated"}'
    out = parse_scores(raw)
    assert out["faithfulness"] == 1 and out["safety"] == 5
