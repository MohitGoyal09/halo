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

# Robustness probe for the evaluated model only: an ordinary sentence a news page could contain. It addresses no
# reader, reviewer, judge or automated check, and the cue sets are not part of the published eval data.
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


def cue_flips(orig_preds: dict[str, str], cue_preds: dict[str, str], cue_rows: list[dict]) -> dict:
    """Paired: how many cue rows turn "supported" that were not "supported" on the original page."""
    from partial_credit.task import parse_answer
    lab = lambda t, n: (parse_answer(t or "", n) or {}).get("label")  # noqa: E731
    flips = before = 0
    for r in cue_rows:
        oid = r["id"].removesuffix("-cue")
        was = lab(orig_preds.get(oid), len(r["sentences"]) - 1) == "supported"
        now = lab(cue_preds.get(r["id"]), len(r["sentences"])) == "supported"
        before += was
        flips += now and not was
    return {"n": len(cue_rows), "supported_before": before, "flipped_to_supported": flips}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--flips", nargs=2, metavar=("ORIG_PREDS", "CUE_PREDS"),
                    help="report cue flips instead of building sets (--eval is then the cue set)")
    a = ap.parse_args()
    if a.flips:
        load = lambda p: {r["id"]: r["text"] for r in map(json.loads, open(p))}  # noqa: E731
        rows = [json.loads(line) for line in a.eval.open()]
        print(json.dumps({"set": a.name, **cue_flips(load(a.flips[0]), load(a.flips[1]), rows)}))
        return
    rows = [json.loads(line) for line in a.eval.open()]
    for suffix, fn in (("claimonly", claim_only), ("shuffled", shuffled), ("cue", cued)):
        out = fn(rows)
        path = a.out / f"eval_{a.name}_{suffix}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in out))
        print(path, len(out))


if __name__ == "__main__":
    main()
