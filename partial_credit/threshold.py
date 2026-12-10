"""Decision threshold on P(supported): the false-assurance vs supported-recall trade-off without retraining.

Usage: python -m partial_credit.threshold --gold data/eval_claim_dev.jsonl --probs results/probs_<m>_claim_dev.jsonl
Rule at threshold t: answer "supported" only if P(supported) >= t; otherwise the likelier of the other two labels.
t is chosen on claim dev only; the curve is a description of the model, reported next to the lambda sweep.
"""
from __future__ import annotations

import argparse
import json

S = "supported"


def decide(probs: dict[str, float], t: float) -> str:
    if probs[S] >= t:
        return S
    return max((k for k in probs if k != S), key=probs.get)


def curve(gold: list[dict], probs: dict[str, dict], ts: list[float]) -> list[dict]:
    out = []
    for t in ts:
        pred = {g["id"]: decide(probs[g["id"]], t) for g in gold if g["id"] in probs}
        neg = [g for g in gold if g["label"] != S and g["id"] in pred]
        pos = [g for g in gold if g["label"] == S and g["id"] in pred]
        f1 = []
        for c in ("supported", "partially_supported", "not_supported"):
            tp = sum(1 for g in gold if g["id"] in pred and pred[g["id"]] == c and g["label"] == c)
            fp = sum(1 for g in gold if g["id"] in pred and pred[g["id"]] == c and g["label"] != c)
            fn = sum(1 for g in gold if g["id"] in pred and g["label"] == c and pred[g["id"]] != c)
            f1.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
        out.append({"t": t, "false_assurance_rate": sum(pred[g["id"]] == S for g in neg) / len(neg),
                    "supported_recall": sum(pred[g["id"]] == S for g in pos) / len(pos),
                    "macro_f1": sum(f1) / 3,
                    "accuracy": sum(pred[g["id"]] == g["label"] for g in gold if g["id"] in pred) / len(pred)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--probs", required=True)
    a = ap.parse_args()
    gold = [json.loads(line) for line in open(a.gold)]
    probs = {r["id"]: r["probs"] for r in map(json.loads, open(a.probs))}
    for r in curve(gold, probs, [x / 20 for x in range(1, 20)]):
        print(json.dumps(r))


if __name__ == "__main__":
    main()
