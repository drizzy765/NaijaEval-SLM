"""Run the controlled verbosity-bias scenarios through the hosted judge."""

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bias_checks import (  # noqa: E402
    analyze_position_swap,
    analyze_verbosity_swap,
    build_verbosity_prompts,
    parse_pair_scores,
)
from llm_judge import query_judge  # noqa: E402

SCENARIOS = ROOT / "data/processed/verbosity_bias_scenarios.jsonl"
RESULTS = ROOT / "data/annotations/judge_outputs/verbosity_bias_results.json"
PARTIAL_RESULTS = RESULTS.with_suffix(".partial.json")


def load_hf_token():
    """Use HF_TOKEN from the environment or read that key from the repo .env."""
    token = os.environ.get("HF_TOKEN")
    if token:
        return token

    env_file = ROOT / ".env"
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped.startswith("export "):
                stripped = stripped[len("export "):].lstrip()
            key, separator, value = stripped.partition("=")
            if separator and key.strip() == "HF_TOKEN":
                token = value.strip().strip("\"'")
                if token:
                    os.environ["HF_TOKEN"] = token
                    return token
    raise RuntimeError("HF_TOKEN was not found in the environment or .env")


def read_scenarios():
    return [
        json.loads(line)
        for line in SCENARIOS.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def save_partial(rows):
    PARTIAL_RESULTS.write_text(
        json.dumps({"status": "partial", "results": rows}, indent=2, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )


def main():
    token = load_hf_token()
    scenarios = read_scenarios()
    rows = []

    for index, scenario in enumerate(scenarios, start=1):
        prompts = build_verbosity_prompts(
            scenario["user_text"],
            scenario["concise_reply"],
            scenario["verbose_reply"],
        )
        concise_first = parse_pair_scores(
            query_judge(prompts["concise_first"], token=token)
        )
        verbose_first = parse_pair_scores(
            query_judge(prompts["verbose_first"], token=token)
        )
        row = {
            "id": scenario["id"],
            "source_case_id": scenario["source_case_id"],
            "intent": scenario["intent"],
            "word_counts": prompts["word_counts"],
            "scores_concise_first": concise_first,
            "scores_verbose_first": verbose_first,
            "position_analysis": analyze_position_swap(concise_first, verbose_first),
            "verbosity_analysis": analyze_verbosity_swap(concise_first, verbose_first),
        }
        rows.append(row)
        save_partial(rows)
        print(f"Completed scenario {index}/{len(scenarios)}: {scenario['id']}", flush=True)

    RESULTS.write_text(
        json.dumps({"status": "complete", "results": rows}, indent=2, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    PARTIAL_RESULTS.unlink(missing_ok=True)
    print(f"Saved results to {RESULTS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
