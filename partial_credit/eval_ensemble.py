"""Judge-runnable eval of the E7-S ensemble: each member decodes greedily with transformers, then the vote.

    python -m partial_credit.eval_ensemble --out /tmp/pc_eval            # E7-S, all members from the public HF repos
    python -m partial_credit.eval_ensemble --members Qwen/Qwen3-4B-Instruct-2507 --supported-votes 0   # base model

A cold run downloads about 65 GB of weights (six 8 GB members and one 16 GB member), loaded one at a time.

Members (ties go to the first one): see MEMBERS. A member marked structured answers with per-fact checks
(task.SYSTEM_STRUCTURED, up to 768 new tokens); only its final label enters the vote. Prints one JSON line with
false_assurance_rate, supported_recall and macro_f1 of the vote, plus each member's own metrics.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from collections import Counter
from pathlib import Path

from partial_credit.eval_hf import load_rows

# (model id, structured). The first member breaks ties (best single model on dev).
MEMBERS = [
    ("Rockerleo/partial-credit-c6-fact-checks", True),
    ("Rockerleo/partial-credit-qwen3-4b", False),
    ("Rockerleo/partial-credit-c8-fact-checks-grpo", True),
    ("Rockerleo/partial-credit-c9-clean", False),
    ("Rockerleo/partial-credit-c10-fact-checks-clean", True),
    ("Rockerleo/partial-credit-qwen3-8b", False),
    ("Rockerleo/partial-credit-grpo", False),
]


def generate(model_id: str, rows: list[dict], batch: int, structured: bool) -> dict[str, str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from partial_credit.task import prompt_messages

    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
                                                 device_map="cuda").eval()
    texts = [tok.apply_chat_template(prompt_messages(r["claim"], r["sentences"], structured=structured),
                                     tokenize=False, add_generation_prompt=True) for r in rows]
    order = sorted(range(len(rows)), key=lambda i: len(texts[i]))
    out: dict[str, str] = {}
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=768 if structured else 96, do_sample=False,
                                 pad_token_id=tok.pad_token_id or tok.eos_token_id)
        for i, g in zip(idx, gen[:, enc["input_ids"].shape[1]:]):
            out[rows[i]["id"]] = tok.decode(g, skip_special_tokens=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return out


SUPPORTED_VOTES = 5  # E7-S: "supported" needs at least 5 of 7 members (chosen on dev by a pre-registered rule)


def _majority(labels: list[str | None], exclude: str | None = None) -> str | None:
    """Most common parsed label (other than `exclude`); ties go to the earliest member holding a tied label."""
    c = Counter(x for x in labels if x and x != exclude).most_common()
    if not c:
        return None
    tied = {lab for lab, n in c if n == c[0][1]}
    return next(x for x in labels if x in tied)


def vote(rows: list[dict], member_preds: list[dict[str, str]], supported_votes: int | None = None) -> dict[str, str]:
    """Majority label over members whose answer parses; ties go to the earliest member holding a tied label.

    With supported_votes=k (E7-S), "supported" is output only when at least k members say it; otherwise the label is
    the majority among the members' other labels. The vote outputs a label only (empty evidence). A claim where no
    member's answer parses gets an empty output, which the metrics score as wrong (as eval_hf does).
    """
    from partial_credit.task import parse_answer, render_answer
    out = {}
    for r in rows:
        labels = [(parse_answer(p.get(r["id"], ""), len(r["sentences"])) or {}).get("label") for p in member_preds]
        if supported_votes and sum(x == "supported" for x in labels) >= supported_votes:
            lab = "supported"
        else:
            lab = _majority(labels, exclude="supported" if supported_votes else None)
        out[r["id"]] = render_answer(lab, []) if lab else ""
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="claim_test")
    ap.add_argument("--out", default="/tmp/pc_eval")
    ap.add_argument("--seed", type=int, default=0, help="bootstrap seed only; decoding is greedy, so it does not change predictions")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--members", default="", help="override: comma list of model_id[:s] (s = structured)")
    ap.add_argument("--supported-votes", type=int, default=SUPPORTED_VOTES, help="0 = plain majority (E7)")
    a = ap.parse_args()
    from partial_credit.metrics import score

    members = ([(m.split(":")[0], m.endswith(":s")) for m in a.members.split(",")] if a.members else MEMBERS)
    rows = load_rows(a.split, None)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0, preds, per = time.time(), [], {}
    keep = ("false_assurance_rate", "supported_recall", "macro_f1", "accuracy", "parse_fail_rate")
    for model_id, structured in members:
        p = generate(model_id, rows, a.batch, structured)
        preds.append(p)
        name = model_id.replace("/", "__")
        (out / f"preds_{name}_{a.split}.jsonl").write_text("".join(json.dumps({"id": i, "text": t}) + "\n"
                                                                   for i, t in p.items()))
        m = score(rows, p, seed=a.seed, n_boot=200)
        per[model_id] = {k: m[k] for k in keep}
    plain = score(rows, vote(rows, preds), seed=a.seed, n_boot=200)
    k = a.supported_votes or None
    res = score(rows, vote(rows, preds, k), seed=a.seed)
    name = (f"single model {members[0][0]}" if len(members) == 1
            else f"E7-S (supported needs {k} votes)" if k else "E7 majority vote")
    line = {"model": name, "split": a.split,
            "members_list": [m for m, _ in members], "decoding": "greedy",
            "seed": a.seed, "minutes": round((time.time() - t0) / 60, 1),
            **{k: res[k] for k in ("n", *keep, "fa_count", "supported_count", "macro_f1_ci95",
                                   "false_assurance_rate_ci95", "confusion")},
            "plain_majority": {x: plain[x] for x in keep}, "members": per}
    (out / f"metrics_E7S_{a.split}.json").write_text(json.dumps(line, indent=1))
    print(json.dumps(line))


if __name__ == "__main__":
    main()
