"""C5: boundary examples built from WiCE TRAIN only (round 2). Not shipped: C5 failed the dev rule, so this has no
dev/test claim-text filter (build_wice and build_structured do). Usage:
  python -m partial_credit.augment_boundary --wice path/to/wice --base data/sft_train.jsonl --out data/sft_train_c5.jsonl

Two edits of a training page, each with a known new label:
- S -> P: a supported claim with 2+ subclaims. Delete every sentence that supports one subclaim j, but only when
  every other subclaim keeps a supporting set that shares no sentence with the deleted ones. The claim is now
  partially supported; the evidence is the kept sets of the other subclaims.
- P -> N: a partially supported claim. Delete every sentence in any subclaim's supporting sets. Nothing in the
  claim is supported any more: not_supported, empty evidence.
Pages are then cut with the usual cap. Risk: WiCE may not list every redundant supporting sentence, so a deleted
fact can survive elsewhere on the page (label noise in the added rows); the dev comparison measures the net effect.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from partial_credit.task import MAX_EVIDENCE_IDS, cap_sentences, prompt_messages, render_answer


def remove(sentences: list[str], drop: set[int]) -> tuple[list[str], dict[int, int]]:
    keep = [i for i in range(len(sentences)) if i not in drop]
    return [sentences[i] for i in keep], {old: new for new, old in enumerate(keep)}


def s_to_p(claim: dict, subs: list[dict], rng: random.Random) -> dict | None:
    order = list(range(len(subs)))
    rng.shuffle(order)
    for j in order:
        drop = {i for s in subs[j]["supporting_sentences"] for i in s}
        if not drop:
            continue
        kept_sets = []
        for i, sub in enumerate(subs):
            if i == j:
                continue
            ok = [s for s in sub["supporting_sentences"] if s and not (set(s) & drop)]
            if not ok:
                break
            kept_sets.append(min(ok, key=len))
        else:
            sents, remap = remove(claim["evidence"], drop)
            ev = sorted({remap[i] for s in kept_sets for i in s})
            sents = cap_sentences(sents)
            if not ev or max(ev) >= len(sents) or len(ev) > MAX_EVIDENCE_IDS:
                continue
            return {"claim": claim["claim"], "sentences": sents, "label": "partially_supported", "evidence": ev}
    return None


def p_to_n(claim: dict, subs: list[dict]) -> dict | None:
    drop = {i for sub in subs for s in sub["supporting_sentences"] for i in s}
    drop |= {i for s in claim["supporting_sentences"] for i in s}
    if not drop:
        return None
    sents, _ = remove(claim["evidence"], drop)
    sents = cap_sentences(sents)
    return {"claim": claim["claim"], "sentences": sents, "label": "not_supported", "evidence": []} if sents else None


def build(wice: Path, seed: int = 0) -> tuple[list[dict], dict]:
    root = wice / "data" / "entailment_retrieval"
    claims = [json.loads(line) for line in (root / "claim" / "train.jsonl").open()]
    subs = defaultdict(list)
    for r in map(json.loads, (root / "subclaim" / "train.jsonl").open()):
        subs[r["meta"]["id"].rsplit("-", 1)[0]].append(r)
    rng = random.Random(seed)
    rows, stats = [], defaultdict(int)
    for c in claims:
        ss = subs.get(c["meta"]["id"], [])
        if c["label"] == "supported" and len(ss) >= 2:
            ex = s_to_p(c, ss, rng)
            stats["S->P made" if ex else "S->P no clean split"] += 1
        elif c["label"] == "partially_supported":
            ex = p_to_n(c, ss)
            stats["P->N made" if ex else "P->N skipped"] += 1
        else:
            continue
        if ex:
            rows.append({"messages": prompt_messages(ex["claim"], ex["sentences"]) + [
                {"role": "assistant", "content": render_answer(ex["label"], ex["evidence"])}]})
    return rows, dict(stats)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wice", type=Path, required=True)
    ap.add_argument("--base", type=Path, default=Path("data/sft_train.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("data/sft_train_c5.jsonl"))
    a = ap.parse_args()
    added, stats = build(a.wice)
    base = a.base.read_text().splitlines()
    a.out.write_text("\n".join(base) + "\n" + "".join(json.dumps(r) + "\n" for r in added))
    print(json.dumps({"base_rows": len(base), "added": len(added), **stats}))


if __name__ == "__main__":
    main()
