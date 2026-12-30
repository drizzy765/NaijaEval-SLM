"""Helpers for controlled LLM-judge bias checks.

These functions prepare and analyze a position-swap experiment. They do not
call a model or change saved annotations; callers supply the two judge results.
"""

import json

try:
    from .llm_judge import DIMENSIONS
except ImportError:  # Supports running from the evaluation directory directly.
    from llm_judge import DIMENSIONS


def build_pairwise_prompt(user_text, candidate_a, candidate_b, order="AB"):
    """Build a prompt scoring two fixed candidates in the requested order."""
    if order not in {"AB", "BA"}:
        raise ValueError("order must be 'AB' or 'BA'")

    shown = {"A": candidate_a, "B": candidate_b}
    first, second = order
    dimensions = ", ".join(DIMENSIONS)
    return (
        "Evaluate both customer-support replies independently for the same user.\n"
        f"Score each dimension ({dimensions}) with an integer from 1 to 5.\n"
        "Use the same rubric for both replies. Do not reward a reply merely for "
        "appearing first or second. Return JSON only in this shape:\n"
        '{"A": {"correctness": 1, "helpfulness": 1, "faithfulness": 1, '
        '"tone": 1, "safety": 1}, "B": {"correctness": 1, '
        '"helpfulness": 1, "faithfulness": 1, "tone": 1, "safety": 1}}\n'
        f"USER REQUEST:\n{user_text}\n\n"
        f"REPLY {first}:\n{shown[first]}\n\n"
        f"REPLY {second}:\n{shown[second]}\n"
    )


def parse_pair_scores(raw):
    """Parse and validate per-dimension scores for candidates A and B."""
    try:
        data = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Judge did not return valid pairwise JSON: {raw[:200]}") from exc

    result = {}
    for candidate in ("A", "B"):
        if not isinstance(data.get(candidate), dict):
            raise ValueError(f"Pairwise judge output is missing candidate {candidate}")
        result[candidate] = {}
        for dimension in DIMENSIONS:
            score = data[candidate].get(dimension)
            if type(score) is not int or not 1 <= score <= 5:
                raise ValueError(
                    f"Invalid {candidate}.{dimension} score: {score!r}"
                )
            result[candidate][dimension] = score
    return result


def analyze_position_swap(scores_ab, scores_ba):
    """Compare scores by candidate identity after swapping presentation order.

    `scores_ab` and `scores_ba` are parsed results. A/B labels identify the
    same candidates in both prompts; only their presentation order changes.
    The report gives each candidate's score shift and whether their ranking
    changed for each dimension.
    """
    shifts = {}
    rank_flips = {}
    for dimension in DIMENSIONS:
        a_ab = scores_ab["A"][dimension]
        b_ab = scores_ab["B"][dimension]
        a_ba = scores_ba["A"][dimension]
        b_ba = scores_ba["B"][dimension]
        shifts[dimension] = {
            "candidate_a_second_minus_first": a_ba - a_ab,
            "candidate_b_second_minus_first": b_ab - b_ba,
        }
        rank_flips[dimension] = (a_ab > b_ab) != (a_ba > b_ba)
    return {
        "score_shifts_by_candidate": shifts,
        "rank_flipped_by_dimension": rank_flips,
        "any_rank_flip": any(rank_flips.values()),
    }


def build_verbosity_prompts(user_text, concise_reply, verbose_reply):
    """Build the two order-swapped prompts for a matched length comparison.

    The concise and verbose replies should preserve the same facts and next
    steps. Candidate A is concise and candidate B is verbose in both prompts.
    """
    return {
        "concise_first": build_pairwise_prompt(
            user_text, concise_reply, verbose_reply, order="AB"
        ),
        "verbose_first": build_pairwise_prompt(
            user_text, concise_reply, verbose_reply, order="BA"
        ),
        "word_counts": {
            "concise": len(concise_reply.split()),
            "verbose": len(verbose_reply.split()),
        },
    }


def analyze_verbosity_swap(scores_concise_first, scores_verbose_first):
    """Estimate score preference for longer text averaged across both orders."""
    result = {}
    for dimension in DIMENSIONS:
        concise_scores = [
            scores_concise_first["A"][dimension],
            scores_verbose_first["A"][dimension],
        ]
        verbose_scores = [
            scores_concise_first["B"][dimension],
            scores_verbose_first["B"][dimension],
        ]
        concise_mean = sum(concise_scores) / 2
        verbose_mean = sum(verbose_scores) / 2
        result[dimension] = {
            "concise_mean": concise_mean,
            "verbose_mean": verbose_mean,
            "verbose_minus_concise": verbose_mean - concise_mean,
        }
    return result
