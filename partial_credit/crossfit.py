"""P13 cross-fitting: split SFT files and GRPO-format train claims into 2 folds by Wikipedia article, then build the
distilled SFT file from the cross-fitted D3 vote.

  python -m partial_credit.crossfit split --wice ~/research/data/wice
  python -m partial_credit.crossfit distill --preds-dir results/crossfit
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from partial_credit.task import parse_answer, render_answer

VIEWS = {"v2": "sft_train.jsonl", "c6": "sft_train_c6.jsonl", "c9": "sft_train_c9.jsonl"}


def fold_of(title: str) -> int:
    return int(hashlib.sha256(title.encode()).hexdigest(), 16) % 2


def claim_of(row: dict) -> str:
    user = next(m["content"] for m in row["messages"] if m["role"] == "user")
    return user.split("\n\nSource sentences:")[0].removeprefix("Claim: ")


def title_map(wice: Path) -> dict[str, str]:
    root = wice / "data" / "entailment_retrieval"
    out = {}
    for kind in ("claim", "subclaim"):
        for line in (root / kind / "train.jsonl").open():
            r = json.loads(line)
            out[r["claim"]] = r["meta"]["claim_title"]
    return out


def split(wice: Path) -> None:
    titles = title_map(wice)
    for view, f in VIEWS.items():
        rows = [json.loads(line) for line in Path("data", f).open()]
        parts, missing = ([], []), 0
        for r in rows:
            t = titles.get(claim_of(r))
            missing += t is None
            parts[fold_of(t or claim_of(r))].append(r)
        for k in (0, 1):
            Path("data", f"cf_{view}_fold{k}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in parts[k]))
        print(view, "fold sizes", len(parts[0]), len(parts[1]), "unmatched", missing)
    meta = {}
    for line in (wice / "data/entailment_retrieval/claim/train.jsonl").open():
        r = json.loads(line)
        meta["wice-claim-train-" + r["meta"]["id"]] = r["meta"]["claim_title"]
    prompts = [json.loads(line) for line in Path("data/grpo_prompts.jsonl").open()]
    for k in (0, 1):
        sel = [p for p in prompts if fold_of(meta[p["id"]]) == k]
        Path("data", f"cf_claims_fold{k}.jsonl").write_text("".join(json.dumps(p) + "\n" for p in sel))
        print("claims fold", k, len(sel))


def distill(preds_dir: Path) -> None:
    """Replace each train CLAIM row's target in sft_train.jsonl with the cross-fitted D3 vote."""
    claims = {}
    for k in (0, 1):
        for line in Path("data", f"cf_claims_fold{k}.jsonl").open():
            r = json.loads(line)
            claims[r["claim"]] = r
    load = lambda f: {r["id"]: r["text"] for r in map(json.loads, f.open())}  # noqa: E731
    preds = {v: {**load(preds_dir / f"preds_cf-{v}-fold0_cf_claims_fold1.jsonl"),
                 **load(preds_dir / f"preds_cf-{v}-fold1_cf_claims_fold0.jsonl")} for v in VIEWS}
    rows = [json.loads(line) for line in Path("data/sft_train.jsonl").open()]
    changed = agree = n = 0
    out = []
    for r in rows:
        c = claims.get(claim_of(r))
        if c is not None:
            n += 1
            answers = [parse_answer(preds[v].get(c["id"], ""), len(c["sentences"])) for v in VIEWS]
            labels = [a["label"] if a else None for a in answers]
            counts = {x: labels.count(x) for x in set(labels) if x}
            if counts:
                top = max(counts.values())
                lab = next(x for x in labels if x and counts[x] == top)
                ev = next(a["evidence"] for a in answers if a and a["label"] == lab)
                new = render_answer(lab, ev if lab != "not_supported" else [])
                old = r["messages"][-1]["content"]
                agree += json.loads(old)["label"] == lab
                if new != old:
                    changed += 1
                    r = {**r, "messages": r["messages"][:-1] + [{"role": "assistant", "content": new}]}
        out.append(r)
    Path("data/sft_train_distilled.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))
    print(f"claim rows {n}; vote label = WiCE label on {agree}; targets changed {changed}; total rows {len(out)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["split", "distill"])
    ap.add_argument("--wice", type=Path, default=Path.home() / "research/data/wice")
    ap.add_argument("--preds-dir", type=Path, default=Path("results/crossfit"))
    a = ap.parse_args()
    split(a.wice) if a.cmd == "split" else distill(a.preds_dir)


if __name__ == "__main__":
    main()
