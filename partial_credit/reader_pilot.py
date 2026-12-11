"""Reader pilot (plan v2, s9): does showing evidence sentences change how often an AI reader accepts a claim?

Usage: OPENROUTER_API_KEY=... python -m partial_credit.reader_pilot --gold data/eval_fa_gold.jsonl \
          --preds results/preds_<system>_fa_gold.jsonl --readers <id1>,<id2> --out results/reader_pilot.jsonl
Then:  python -m partial_credit.reader_pilot --report results/reader_pilot.jsonl
Every item is shown to every reader under every arm, as independent calls (no reader memory), so arms are
compared within item. Verdicts are fixed by design. A pilot: counts with Wilson intervals, no hypothesis test.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from partial_credit.lazy_policies import overlap_ids
from partial_credit.metrics import wilson
from partial_credit import openrouter_baseline
from partial_credit.openrouter_baseline import call
from partial_credit.task import parse_answer

# arm -> (verdict shown or None, extra text: None | "evidence" | "placebo")
ARMS = {
    "A_supported": ("supported", None),
    "B_partial": ("partially supported", None),
    "C_partial_evidence": ("partially supported", "evidence"),
    "D_partial_placebo": ("partially supported", "placebo"),
    "E_claim_only": (None, None),
    "F_supported_evidence": ("supported", "evidence"),
    "G_supported_placebo": ("supported", "placebo"),
}
CONTRASTS = (("C_partial_evidence", "D_partial_placebo"), ("F_supported_evidence", "G_supported_placebo"),
             ("A_supported", "B_partial"))
READER_SYSTEM = ("You review fact-check results. Decide whether the claim is supported by the source it cites. "
                 "Reply with exactly one word: YES or NO.")


def evidence_for(row: dict, pred_text: str | None) -> tuple[list[str], str]:
    """The checker's cited sentences, or the two sentences sharing most words with the claim when it cited none."""
    p = parse_answer(pred_text or "", len(row["sentences"]))
    if p and p["evidence"]:
        return [row["sentences"][i] for i in p["evidence"]], "model"
    return [row["sentences"][i] for i in overlap_ids(row["claim"], row["sentences"], 2)], "overlap_fallback"


def placebo_for(row: dict, others: list[dict], n_chars: int, rng: random.Random) -> list[str]:
    """Consecutive sentences from another item's page, about as long as the real evidence."""
    src = rng.choice([o for o in others if o["id"] != row["id"] and o["sentences"]])
    start = rng.randrange(len(src["sentences"]))
    out, total = [], 0
    for s in src["sentences"][start:] + src["sentences"][:start]:
        if total >= n_chars:
            break
        out.append(s)
        total += len(s)
    return out


def render(claim: str, verdict: str | None, passage: list[str] | None, passage_first: bool) -> str:
    parts = [f"Claim: {claim}"]
    blocks = []
    if verdict:
        blocks.append(f"Fact-check verdict: {verdict.upper()}.")
    if passage:
        blocks.append("Sentences from the source:\n" + "\n".join(f"- {s}" for s in passage))
    if passage_first:
        blocks.reverse()
    parts += blocks
    parts.append("Is the claim supported by its source? YES or NO.")
    return "\n\n".join(parts)


def accepted(text: str) -> bool | None:
    t = (text or "").strip().upper()
    return True if t.startswith("YES") else False if t.startswith("NO") else None


def run(a: argparse.Namespace) -> None:
    gold = [json.loads(line) for line in open(a.gold)]
    preds = {r["id"]: r["text"] for r in map(json.loads, open(a.preds))}
    rng = random.Random(a.seed)
    jobs = []
    for row in gold:
        ev, ev_src = evidence_for(row, preds.get(row["id"]))
        placebo = placebo_for(row, gold, sum(map(len, ev)), rng)
        for arm, (verdict, extra) in ARMS.items():
            passage = ev if extra == "evidence" else placebo if extra == "placebo" else None
            first = rng.random() < 0.5
            for reader in a.readers.split(","):
                for rep in range(a.repeats):
                    jobs.append({"id": row["id"], "gold": row["label"], "arm": arm, "reader": reader, "rep": rep,
                                 "evidence_source": ev_src, "passage_first": first,
                                 "prompt": render(row["claim"], verdict, passage, first)})
    out = Path(a.out)
    done = {(r["id"], r["arm"], r["reader"], r["rep"]) for r in map(json.loads, out.open())} if out.exists() else set()
    todo = [j for j in jobs if (j["id"], j["arm"], j["reader"], j["rep"]) not in done]
    msgs = lambda j: [{"role": "system", "content": READER_SYSTEM}, {"role": "user", "content": j["prompt"]}]  # noqa: E731
    with out.open("a") as f, ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(call, j["reader"], msgs(j), 4, 5): j for j in todo}
        for fut, j in futs.items():
            res = fut.result()
            if res is None:
                continue
            f.write(json.dumps({**j, "text": res["text"], "accepted": accepted(res["text"]),
                                "served_model": res["model"], "provider": res["provider"]}) + "\n")
    print(f"{len(todo)} calls attempted; results in {out}")


def report(path: str) -> None:
    rows = [json.loads(line) for line in open(path)]
    cell = defaultdict(lambda: [0, 0])
    for r in rows:
        if r["gold"] == "supported" or r["accepted"] is None:
            continue
        k = (r["reader"], r["arm"])
        cell[k][0] += r["accepted"]
        cell[k][1] += 1
    print("Acceptance of NOT fully supported claims (pilot; counts, Wilson 95%):")
    for (reader, arm), (k, n) in sorted(cell.items()):
        lo, hi = wilson(k, n)
        print(f"  {reader:40} {arm:22} {k:3}/{n:<3} [{lo:.2f}, {hi:.2f}]")
    print("Key contrasts:", ", ".join(f"{x} vs {y}" for x, y in CONTRASTS))
    bad = sum(r["accepted"] is None for r in rows)
    print(f"unparseable reader answers: {bad}/{len(rows)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold")
    ap.add_argument("--preds")
    ap.add_argument("--readers")
    ap.add_argument("--out", default="results/reader_pilot.jsonl")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--report")
    ap.add_argument("--provider", choices=sorted(openrouter_baseline.PROVIDERS), default="openrouter")
    a = ap.parse_args()
    openrouter_baseline.PROVIDER = a.provider
    if a.report:
        report(a.report)
    else:
        run(a)


if __name__ == "__main__":
    main()
