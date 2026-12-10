"""Autoresearch scorer for the task prompt (claim dev only). Binary criteria per item, plus guard metrics.

python .autoresearch/pc/score.py [round]   reads outputs.json, appends to results.jsonl, prints the table
Criteria: C1 parses (strict parser); C2 label correct; C3 not a false "supported"; C4 evidence valid
(not_supported with no ids, or supported/partial citing at least one gold-evidence sentence).
Keep rule: a prompt replaces the best only if macro-F1 rises and false assurance does not rise (C3 alone
rewards never saying "supported", the lazy-policy trap), and the binary total does not fall.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, ".")
from partial_credit.metrics import score  # noqa: E402
from partial_credit.task import parse_answer  # noqa: E402

D = Path(".autoresearch/pc")
gold = {r["id"]: r for r in map(json.loads, open("data/eval_claim_dev.jsonl"))}


def binary(g, text):
    p = parse_answer(text, len(g["sentences"]))
    c1 = p is not None
    c2 = c1 and p["label"] == g["label"]
    c3 = not (c1 and p["label"] == "supported" and g["label"] != "supported")
    union = {i for s in g["gold_sets"] for i in s}
    c4 = c1 and ((p["label"] == "not_supported" and not p["evidence"]) or
                 (p["label"] != "not_supported" and bool(set(p["evidence"]) & union)))
    return [c1, c2, c3, c4]


rnd = sys.argv[1] if len(sys.argv) > 1 else "?"
cands = {c["name"]: c["text"] for c in json.load(open(D / "candidates.json"))}
with open(D / "results.jsonl", "a") as log:
    for o in json.load(open(D / "outputs.json")):
        preds = {r["id"]: r["text"] for r in o["preds"]}
        rows = [gold[i] for i in preds]
        crit = [binary(gold[i], t) for i, t in preds.items()]
        tot = [sum(c[k] for c in crit) for k in range(4)]
        m = score(rows, preds, n_boot=200)
        rec = {"round": rnd, "name": o["name"], "n": len(rows), "binary_total": sum(tot), "max": 4 * len(rows),
               "criteria": dict(zip(["parses", "label_correct", "no_false_supported", "evidence_valid"], tot)),
               "macro_f1": m["macro_f1"], "fa": m["false_assurance_rate"], "s_recall": m["supported_recall"],
               "mean_reward": m["mean_reward"], "confusion": m["confusion"], "prompt_text": cands.get(o["name"])}
        log.write(json.dumps(rec) + "\n")
        print(f"{o['name']:24} total {sum(tot):4}/{4 * len(rows)}  {tot}  macroF1 {m['macro_f1']:.3f}  "
              f"FA {m['false_assurance_rate']:.3f}  S-rec {m['supported_recall']:.3f}  reward {m['mean_reward']:+.3f}")
