"""Round 3 (R3b): drop training claim rows whose WiCE label a frontier relabel contests. Train only.

  python -m partial_credit.clean_labels --relabel results/gemini_relabel_train_claims.jsonl

A claim row is contested when the relabel parses and its label differs from the WiCE label. Unparsed or missing
relabels keep the row. Writes data/sft_train_c9.jsonl (from sft_train.jsonl) and data/sft_train_c10.jsonl (from
sft_train_c6.jsonl), dropping only rows whose claim text is a contested claim (subclaim rows have their own text and
are kept), and results/label_cleaning.json with the counts and the confusion of relabel vs WiCE.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from partial_credit.task import parse_answer

_CLAIM = re.compile(r"\AClaim: (.*?)\n\nSource sentences:", re.S)


def claim_of(row: dict) -> str:
    return _CLAIM.match(row["messages"][1]["content"]).group(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--relabel", type=Path, required=True)
    ap.add_argument("--prompts", type=Path, default=Path("data/grpo_prompts.jsonl"))
    a = ap.parse_args()
    gold = {r["id"]: r for r in map(json.loads, a.prompts.open())}
    rel = {r["id"]: r["text"] for r in map(json.loads, a.relabel.open())}
    conf, contested = Counter(), set()
    for i, g in gold.items():
        p = parse_answer(rel.get(i, ""), len(g["sentences"]))
        lab = p["label"] if p else "UNPARSED"
        conf[f"{g['label']}->{lab}"] += 1
        if p and lab != g["label"]:
            contested.add(g["claim"])
    stats = {"train_claims": len(gold), "relabelled": len(rel), "contested": len(contested),
             "confusion_wice_to_relabel": dict(sorted(conf.items()))}
    for src, dst in (("data/sft_train.jsonl", "data/sft_train_c9.jsonl"),
                     ("data/sft_train_c6.jsonl", "data/sft_train_c10.jsonl")):
        rows = [json.loads(line) for line in open(src)]
        kept = [r for r in rows if claim_of(r) not in contested]
        Path(dst).write_text("".join(json.dumps(r) + "\n" for r in kept))
        stats[dst] = {"from": len(rows), "kept": len(kept), "dropped": len(rows) - len(kept)}
    Path("results/label_cleaning.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
