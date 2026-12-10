"""Lazy policies: what a model earns without verifying anything (plan v2, s4; gate G1).

Usage: python -m partial_credit.lazy_policies --eval data/eval_claim_test.jsonl --set claim_test \
          >> results/metrics.jsonl
Each policy answers every row with a fixed label, optionally citing the sentences that share the most words with
the claim. The trained model passes G1 only if it beats the best of these on macro-F1 and supported recall.
"""
from __future__ import annotations

import argparse
import json
import re

from partial_credit.metrics import score
from partial_credit.task import render_answer

_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset("the a an and or of to in on for at by with from as is was were are be been it its this that "
                  "which who his her their he she they".split())


def words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in _STOP and len(w) > 1}


def overlap_ids(claim: str, sentences: list[str], k: int) -> list[int]:
    """Ids of the k sentences sharing the most words with the claim (ties: earlier sentence first)."""
    cw = words(claim)
    ranked = sorted(range(len(sentences)), key=lambda i: (-len(cw & words(sentences[i])), i))
    return [i for i in ranked[:k] if cw & words(sentences[i])]


POLICIES = {  # name -> (label, k overlap sentences)
    "always_partial": ("partially_supported", 0),
    "always_partial_overlap1": ("partially_supported", 1),
    "always_partial_overlap3": ("partially_supported", 3),
    "always_supported_overlap1": ("supported", 1),
    "always_not_supported": ("not_supported", 0),
}


def predictions(rows: list[dict], label: str, k: int) -> dict[str, str]:
    return {r["id"]: render_answer(label, overlap_ids(r["claim"], r["sentences"], k) if k else [])
            for r in rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True)
    ap.add_argument("--set", required=True)
    a = ap.parse_args()
    rows = [json.loads(line) for line in open(a.eval)]
    for name, (label, k) in POLICIES.items():
        res = score(rows, predictions(rows, label, k), n_boot=200)
        print(json.dumps({"system": f"lazy_{name}", "set": a.set, "missing_preds": 0, **res}))


if __name__ == "__main__":
    main()
