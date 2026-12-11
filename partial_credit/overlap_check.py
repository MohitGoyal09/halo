"""Train/test overlap check (Halo: judges check duplicates). Usage:
  python -m partial_credit.overlap_check --wice path/to/wice > results/overlap_check.json
Near-duplicate claims: word 3-gram Jaccard >= 0.5 between any WiCE claim-test claim and any train claim or subclaim;
also identical evidence pages (first 300 characters), shared Wikipedia articles, and shared long page sentences
(80+ characters): the share of a test page's long sentences that also appear on some train page.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def grams(text: str, n: int = 3) -> set:
    w = re.findall(r"[a-z0-9]+", text.lower())
    return {tuple(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wice", type=Path, required=True)
    ap.add_argument("--threshold", type=float, default=0.5)
    a = ap.parse_args()
    root = a.wice / "data" / "entailment_retrieval"
    load = lambda p: [json.loads(line) for line in p.open()]  # noqa: E731
    train = load(root / "claim" / "train.jsonl") + load(root / "subclaim" / "train.jsonl")
    test = load(root / "claim" / "test.jsonl")
    tg = [(r["meta"]["id"], grams(r["claim"])) for r in train]
    hits = []
    for r in test:
        g = grams(r["claim"])
        best = max((len(g & t) / max(1, len(g | t)), i) for i, t in tg)
        if best[0] >= a.threshold:
            hits.append([r["meta"]["id"], best[1], round(best[0], 2)])
    page = lambda r: " ".join(r["evidence"] if isinstance(r["evidence"], list) else [r["evidence"]])[:300]  # noqa: E731
    train_pages = {page(r) for r in train}
    train_titles = {r["meta"]["claim_title"] for r in train}
    sents = lambda r: {x.strip() for x in (r["evidence"] if isinstance(r["evidence"], list) else [r["evidence"]])  # noqa: E731
                       if len(x.strip()) >= 80}
    train_sents = set().union(*(sents(r) for r in train))
    share = [len(s & train_sents) / len(s) for s in map(sents, test) if s]
    print(json.dumps({"test_claims": len(test), f"near_dup_claims_jaccard_ge_{a.threshold}": len(hits),
                      "examples": hits[:5], "test_pages_identical_to_a_train_page": sum(page(r) in train_pages for r in test),
                      "test_articles_also_in_train": sum(r["meta"]["claim_title"] in train_titles for r in test),
                      "test_pages_sharing_ge_20pct_long_sentences": sum(x >= 0.2 for x in share),
                      "test_pages_sharing_ge_50pct_long_sentences": sum(x >= 0.5 for x in share),
                      "test_pages_sharing_all_long_sentences": sum(x == 1 for x in share)}, indent=1))


if __name__ == "__main__":
    main()
