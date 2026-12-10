"""Score predictions. Usage:
  python -m partial_credit.metrics --gold data/eval_claim_test.jsonl --pred results/preds_<system>_<set>.jsonl \
      --system sft --set claim_test >> results/metrics.jsonl
pred rows: {"id", "text"} (raw model output). Invalid JSON counts as wrong.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter

from partial_credit.task import LABELS, evidence_f1, parse_answer


def score(gold: list[dict], pred: dict[str, str], seed: int = 0, n_boot: int = 1000) -> dict:
    rows = []
    for g in gold:
        p = parse_answer(pred.get(g["id"], ""), len(g["sentences"]))
        rows.append((g, p))

    def summarize(rs: list) -> dict:
        n = len(rs)
        correct = sum(1 for g, p in rs if p and p["label"] == g["label"])
        neg = [(g, p) for g, p in rs if g["label"] != "supported"]
        fa = sum(1 for g, p in neg if p and p["label"] == "supported")
        f1s = []
        for lab in LABELS:
            tp = sum(1 for g, p in rs if p and p["label"] == lab and g["label"] == lab)
            fp = sum(1 for g, p in rs if p and p["label"] == lab and g["label"] != lab)
            fn = sum(1 for g, p in rs if g["label"] == lab and not (p and p["label"] == lab))
            f1s.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
        ev = [evidence_f1(p["evidence"], g["gold_sets"]) for g, p in rs
              if p and p["label"] == g["label"] and g.get("gold_sets") and g["label"] != "not_supported"]
        ev = [x for x in ev if x is not None]
        return {
            "n": n,
            "accuracy": correct / n if n else 0.0,
            "macro_f1": sum(f1s) / 3,
            "false_assurance_rate": fa / len(neg) if neg else None,
            "parse_fail_rate": sum(1 for _, p in rs if p is None) / n if n else 0.0,
            "evidence_f1_when_correct": sum(ev) / len(ev) if ev else None,
        }

    out = summarize(rows)
    rng = random.Random(seed)
    boots: dict[str, list[float]] = {"accuracy": [], "false_assurance_rate": [], "macro_f1": []}
    for _ in range(n_boot):
        s = summarize([rows[rng.randrange(len(rows))] for _ in rows])
        for k in boots:
            if s[k] is not None:
                boots[k].append(s[k])
    for k, v in boots.items():
        v.sort()
        if v:
            out[f"{k}_ci95"] = [v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]]
    for flag in (False, True):
        part = [(g, p) for g, p in rows if g.get("evidence_cut", False) is flag]
        out[f"evidence_cut_{str(flag).lower()}"] = summarize(part) if part else None
    conf = Counter(f"{g['label']}->{p['label'] if p else 'INVALID'}" for g, p in rows)
    out["confusion"] = dict(sorted(conf.items()))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--system", required=True)
    ap.add_argument("--set", required=True)
    a = ap.parse_args()
    gold = [json.loads(line) for line in open(a.gold)]
    pred = {r["id"]: r["text"] for r in map(json.loads, open(a.pred))}
    missing = sum(1 for g in gold if g["id"] not in pred)
    res = {"system": a.system, "set": a.set, "missing_preds": missing, **score(gold, pred)}
    print(json.dumps(res))


if __name__ == "__main__":
    main()
