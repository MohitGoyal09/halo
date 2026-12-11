"""Score the dev diagnostics (hypothesis tests on what limits accuracy; dev only).

T1 oracle subclaims: label each gold WiCE subclaim, then derive the claim label with WiCE's rule (all supported ->
supported; all not_supported -> not_supported; otherwise partially_supported). T2 oracle evidence: the gold evidence
sentences plus 5 random page sentences instead of the full page.
Usage: python -m partial_credit.diagnose --name shipped
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

from partial_credit.metrics import score
from partial_credit.task import parse_answer, render_answer

S, P, N = "supported", "partially_supported", "not_supported"


def aggregate(labels: list[str | None]) -> str:
    """WiCE's claim rule. An unparseable subclaim answer counts as not checked, i.e. not supported."""
    labels = [x or N for x in labels]
    if all(x == S for x in labels):
        return S
    if all(x == N for x in labels):
        return N
    return P


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    claims = [json.loads(l) for l in open("data/eval_claim_dev.jsonl")]
    subs = {r["id"]: r for r in map(json.loads, open("data/eval_subclaim_dev.jsonl"))}
    sp = {r["id"]: r["text"] for r in map(json.loads, open(f"results/preds_{a.name}_subclaim_dev.jsonl"))}
    by_claim = defaultdict(list)
    for sid, r in subs.items():
        lab = (parse_answer(sp.get(sid, ""), len(r["sentences"])) or {}).get("label")
        by_claim[sid.replace("subclaim", "claim").rsplit("-", 1)[0]].append(lab)
    t1 = {c["id"]: render_answer(aggregate(by_claim[c["id"]]), []) for c in claims if c["id"] in by_claim}
    sub_gold = list(subs.values())
    rows = {
        "T0 full page (shipped, greedy)": score(claims, {r["id"]: r["text"] for r in map(
            json.loads, open("results/preds_sft-v2-ck140_claim_dev.jsonl"))}, n_boot=300),
        "T1 oracle subclaims + WiCE rule": score([c for c in claims if c["id"] in t1], t1, n_boot=300),
        "T2 oracle evidence (gold + 5 random)": score(
            [json.loads(l) for l in open("data/eval_claim_dev_oracle.jsonl")],
            {r["id"]: r["text"] for r in map(json.loads, open(f"results/preds_{a.name}_claim_dev_oracle.jsonl"))},
            n_boot=300),
        "subclaim-level accuracy (for T1)": score(sub_gold, sp, n_boot=300),
    }
    for k, r in rows.items():
        print(f"{k:38} n={r['n']:4} acc {r['accuracy']:.3f} macroF1 {r['macro_f1']:.3f} "
              f"[{r['macro_f1_ci95'][0]:.3f}, {r['macro_f1_ci95'][1]:.3f}] FA {r['false_assurance_rate']:.3f} "
              f"Srec {r['supported_recall']:.3f}")
        print("    ", r["confusion"])


if __name__ == "__main__":
    main()
