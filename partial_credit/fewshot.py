"""Fixed few-shot examples for the frontier baselines (P10 in paper/PREREG.md).

Rule fixed before any score: per label, the shortest WiCE TRAIN claim (by characters) whose gold evidence is visible;
the page is shown as the gold sentences plus their two neighbours on each side (for not_supported, the first five
sentences), renumbered from 0, with the gold evidence remapped to the new ids.
"""
from __future__ import annotations

import json
from pathlib import Path

from partial_credit.task import render_answer, render_user

LABEL_ORDER = ("supported", "partially_supported", "not_supported")


def _example(row: dict) -> tuple[str, str]:
    n = len(row["sentences"])
    gold = sorted({i for g in row["gold_sets"][:1] for i in g})
    keep = sorted({j for i in gold for j in range(max(0, i - 2), min(n, i + 3))}) if gold else list(range(min(5, n)))
    new = {old: k for k, old in enumerate(keep)}
    return render_user(row["claim"], [row["sentences"][i] for i in keep]), render_answer(row["label"], [new[i] for i in gold])


def examples(train_file: str = "data/grpo_prompts.jsonl") -> list[dict]:
    """[user, assistant] message pairs, one per label, in LABEL_ORDER."""
    rows = [json.loads(line) for line in Path(train_file).open()]
    msgs = []
    for lab in LABEL_ORDER:
        cands = [r for r in rows if r["label"] == lab and not r.get("evidence_cut")
                 and (lab == "not_supported" or r["gold_sets"])]
        u, a = _example(min(cands, key=lambda r: (len(r["claim"]), r["id"])))
        msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    return msgs


if __name__ == "__main__":
    ex = examples()
    assert len(ex) == 6 and [m["role"] for m in ex] == ["user", "assistant"] * 3
    for m in ex[1::2]:
        assert json.loads(m["content"])["label"] in LABEL_ORDER
    print("ok", [json.loads(m["content"]) for m in ex[1::2]])
