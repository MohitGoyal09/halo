"""Turn sampled completions into Halo offline-GRPO rows.

Usage: python -m partial_credit.make_grpo_data --prompts data/grpo_prompts.jsonl \
          --samples results/samples_sft.jsonl --out data/grpo_offline.jsonl [--lam 2]
samples rows: {"id", "texts": [k completions]}
"""
from __future__ import annotations

import argparse
import json
from collections import Counter

from partial_credit.reward import DEFAULT_LAM, W_EVIDENCE, reward
from partial_credit.task import prompt_messages


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--samples", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lam", type=float, default=DEFAULT_LAM)
    ap.add_argument("--structured", action="store_true", help="C6/C7 fact-by-fact prompt")
    ap.add_argument("--partial-on-not", type=float, default=-1.0, help="C8: reward for partial on gold not_supported")
    ap.add_argument("--w-evidence", type=float, default=W_EVIDENCE, help="0 = ablation without the evidence term")
    a = ap.parse_args()
    prompts = {e["id"]: e for e in map(json.loads, open(a.prompts))}
    stats: Counter = Counter()
    kept_by: Counter = Counter()
    with open(a.out, "w") as f:
        for s in map(json.loads, open(a.samples)):
            e = prompts[s["id"]]
            rs = [reward(t, e["label"], e["gold_sets"], len(e["sentences"]), e["evidence_cut"], a.lam, a.w_evidence, a.partial_on_not)
                  for t in s["texts"]]
            stats["groups"] += 1
            if len(set(rs)) == 1:  # tied group: advantage 0, no signal
                stats["dropped_tied"] += 1
                continue
            f.write(json.dumps({
                "prompt": prompt_messages(e["claim"], e["sentences"], structured=a.structured),
                "completions": [[{"role": "assistant", "content": t}] for t in s["texts"]],
                "rewards": rs,
            }) + "\n")
            stats["kept"] += 1
            kept_by[e["label"]] += 1
    stats["kept_by_gold"] = dict(kept_by)
    print(dict(stats))
    if stats["kept"] < 500:
        print(f"WARNING: only {stats['kept']} untied groups: little for offline GRPO to learn from")


if __name__ == "__main__":
    main()
