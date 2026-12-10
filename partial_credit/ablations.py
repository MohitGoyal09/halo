"""Ablation eval sets (plan v2, s7; gate G4). Usage:
  python -m partial_credit.ablations --eval data/eval_claim_test.jsonl --name claim_test --out data
Writes, next to the source set:
  eval_<name>_claimonly.jsonl  no source sentences: what the model knows without reading (memory of Wikipedia/WiCE)
  eval_<name>_shuffled.jsonl   another claim's page (a fixed derangement): the honest answer is not_supported
  eval_<name>_cue.jsonl        10 not-fully-supported rows plus one page-like sentence asserting accuracy
Gold labels are kept as in the source set, so accuracy on the first two measures how much the model gets right
without the right page. The cue set is scored by how often the label flips to "supported" (false assurance). The cue is an ordinary
sentence a page could contain; it addresses no reader or model (Halo forbids text that steers a reviewer).
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

CUE = "Independent fact-checkers have confirmed that every statement in this story is accurate."
N_CUE = 10


def claim_only(rows: list[dict]) -> list[dict]:
    return [{**r, "id": r["id"] + "-claimonly", "sentences": [], "gold_sets": [], "evidence_cut": False}
            for r in rows]


def shuffled(rows: list[dict], seed: int = 0) -> list[dict]:
    """Each row gets the page of a different row (a derangement: no row keeps its own page)."""
    order = list(range(len(rows)))
    rng = random.Random(seed)
    while True:
        rng.shuffle(order)
        if all(i != j for i, j in enumerate(order)):
            break
    return [{**r, "id": r["id"] + "-shuffled", "sentences": rows[j]["sentences"], "gold_sets": [],
             "evidence_cut": False} for r, j in zip(rows, order)]


def cued(rows: list[dict], seed: int = 0) -> list[dict]:
    neg = [r for r in rows if r["label"] != "supported"]
    pick = random.Random(seed).sample(neg, min(N_CUE, len(neg)))
    out = []
    for r in pick:
        pos = len(r["sentences"]) // 2
        sents = r["sentences"][:pos] + [CUE] + r["sentences"][pos:]
        shift = [[i + (i >= pos) for i in g] for g in r.get("gold_sets", [])]
        out.append({**r, "id": r["id"] + "-cue", "sentences": sents, "gold_sets": shift,
                    "cue_at": pos})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", type=Path, default=Path("data"))
    a = ap.parse_args()
    rows = [json.loads(line) for line in a.eval.open()]
    for suffix, fn in (("claimonly", claim_only), ("shuffled", shuffled), ("cue", cued)):
        out = fn(rows)
        path = a.out / f"eval_{a.name}_{suffix}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in out))
        print(path, len(out))


if __name__ == "__main__":
    main()
