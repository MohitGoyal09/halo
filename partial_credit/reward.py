"""Offline GRPO reward (plan v2, section 4). A false "supported" costs lam; so does an unparseable answer."""
from __future__ import annotations

from partial_credit.task import evidence_f1, parse_answer

DEFAULT_LAM = 2.0
R_WRONG = -1.0
R_CORRECT = 1.0
W_EVIDENCE = 0.5
R_NOT_SUPPORTED_EMPTY = 1.5  # same maximum as 1 + W_EVIDENCE * 1.0, so no class is favoured at the top


def reward(
    completion: str,
    gold_label: str,
    gold_sets: list[list[int]],
    n_sentences: int,
    evidence_cut: bool,
    lam: float = DEFAULT_LAM,
    w_evidence: float = W_EVIDENCE,
    partial_on_not: float = R_WRONG,
) -> float:
    """Reward of one completion.

    Unparseable: -lam. "supported" on a gold partial or not: -lam. Any other wrong label: -1. Correct
    not_supported: 1.5 with empty evidence, else 1.0. Correct supported or partial: 1 + 0.5 x evidence F1 against
    the best-matching gold set, or 1 alone when the row's evidence was cut by the page cap or it has no gold set.
    partial_on_not: reward for "partially_supported" on a gold not_supported claim (default -1, C8 used -1.5).
    Raises ValueError for lam < 1 (a broken answer would cost less than an ordinary wrong label), for
    partial_on_not >= 1 (a wrong answer would score like a right one) and for w_evidence < 0.
    """
    if lam < 1:
        raise ValueError(f"lam={lam} must be at least 1: below it an unparseable answer beats a wrong label")
    if partial_on_not >= R_CORRECT or w_evidence < 0:
        raise ValueError(f"partial_on_not={partial_on_not} must be below {R_CORRECT}, w_evidence={w_evidence} >= 0")
    pred = parse_answer(completion, n_sentences)
    if pred is None:
        return -lam
    label = pred["label"]
    if label != gold_label:
        if label == "supported":
            return -lam
        # C8: "partially_supported" on a claim the page does not support at all (default: an ordinary wrong label)
        return partial_on_not if (label == "partially_supported" and gold_label == "not_supported") else R_WRONG
    if label == "not_supported":
        return R_NOT_SUPPORTED_EMPTY if not pred["evidence"] else R_CORRECT
    if evidence_cut:
        return R_CORRECT
    f1 = evidence_f1(pred["evidence"], gold_sets)
    return R_CORRECT + (w_evidence * f1 if f1 is not None else 0.0)
