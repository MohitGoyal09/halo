"""C6 (round 2): SFT rows whose target checks each fact of the claim, built from WiCE's own subclaim annotations.

  python -m partial_credit.build_structured --wice path/to/wice --out data/sft_train_c6.jsonl

Claim rows: checks = the claim's WiCE subclaims (fact text, subclaim label, smallest visible supporting set), final
label = the WiCE claim label (it equals the WiCE rule over the subclaim labels), final evidence = union of the
checks' evidence (at most 8 ids). Subclaim rows: one check. Train split only; rows whose claim text is in dev or
test, rows whose needed evidence fell past the page cut, and rows over the SFT token budget are dropped.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from partial_credit.build_wice import chat_tokens, key, load_tokenizer
from partial_credit.task import MAX_CHECKS, MAX_EVIDENCE_IDS, cap_sentences, prompt_messages, render_structured

BUDGET = 8192


def smallest_visible(sets: list[list[int]], n: int) -> list[int] | None:
    ok = [sorted(set(s)) for s in sets if s and max(s) < n and len(set(s)) <= MAX_EVIDENCE_IDS]
    return min(ok, key=len) if ok else None


def check_of(sub: dict, n: int) -> dict | None:
    if sub["label"] == "not_supported":
        return {"fact": sub["claim"], "label": "not_supported", "evidence": []}
    ev = smallest_visible(sub["supporting_sentences"], n)
    return None if ev is None else {"fact": sub["claim"], "label": sub["label"], "evidence": ev}


def row(claim_text: str, sentences: list[str], checks: list[dict], label: str) -> dict | None:
    ev = sorted({i for c in checks for i in c["evidence"]})
    if len(ev) > MAX_EVIDENCE_IDS or len(checks) > MAX_CHECKS:
        return None
    if label == "not_supported":
        ev = []
    elif not ev:
        return None
    return {"messages": prompt_messages(claim_text, sentences, structured=True) + [
        {"role": "assistant", "content": render_structured(checks, label, ev)}]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wice", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("data/sft_train_c6.jsonl"))
    a = ap.parse_args()
    root = a.wice / "data" / "entailment_retrieval"
    load = lambda lvl, sp: [json.loads(line) for line in (root / lvl / f"{sp}.jsonl").open()]  # noqa: E731
    held = {key(r["claim"]) for lvl in ("claim", "subclaim") for sp in ("dev", "test") for r in load(lvl, sp)}
    subs_train = load("subclaim", "train")
    by_claim = defaultdict(list)
    for s in subs_train:
        by_claim[s["meta"]["id"].rsplit("-", 1)[0]].append(s)
    tok = load_tokenizer("Qwen/Qwen3-4B-Instruct-2507")
    stats, rows = Counter(), []
    for c in load("claim", "train"):
        if key(c["claim"]) in held:
            stats["drop: claim text in dev/test"] += 1
            continue
        sents = cap_sentences(c["evidence"])
        checks = [check_of(s, len(sents)) for s in by_claim[c["meta"]["id"]]]
        r = None if not checks or None in checks else row(c["claim"], sents, checks, c["label"])
        stats["claim rows" if r else "drop: evidence cut or too many ids"] += 1
        if r:
            rows.append(r)
    for s in subs_train:
        if key(s["claim"]) in held:
            stats["drop: claim text in dev/test"] += 1
            continue
        sents = cap_sentences(s["evidence"])
        ch = check_of(s, len(sents))
        r = row(s["claim"], sents, [ch], s["label"]) if ch else None
        stats["subclaim rows" if r else "drop: evidence cut or too many ids"] += 1
        if r:
            rows.append(r)
    kept = [r for r in rows if chat_tokens(tok, r["messages"], add_generation_prompt=False) <= BUDGET]
    stats["drop: over token budget"] = len(rows) - len(kept)
    a.out.write_text("".join(json.dumps(r) + "\n" for r in kept))
    print(json.dumps({"rows": len(kept), **stats}))


if __name__ == "__main__":
    main()
