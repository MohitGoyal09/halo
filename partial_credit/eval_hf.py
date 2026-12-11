"""Judge-runnable eval: greedy decoding with transformers, public model and data only (no vLLM, no Modal, no token).

    python -m partial_credit.eval_hf --model Rockerleo/partial-credit-qwen3-4b --out /tmp/pc_eval
    python -m partial_credit.eval_hf --model Qwen/Qwen3-4B-Instruct-2507 --out /tmp/pc_eval

Downloads the eval set from the public HF dataset DATA_REPO, renders the task prompt (partial_credit/task.py), decodes
greedily, and scores with partial_credit/metrics.py. Prints one JSON line: false_assurance_rate, supported_recall
and macro_f1 together (plan v2, s7), with bootstrap CIs (seeded; greedy decoding itself is deterministic).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

DATA_REPO = "Rockerleo/partial-credit-wice-eval"
MAX_NEW_TOKENS = 96  # an answer is {"label": ..., "evidence": [<= 8 ids]}: about 40 tokens


def load_rows(split: str, limit: int | None) -> list[dict]:
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(DATA_REPO, f"{split}.jsonl", repo_type="dataset")
    rows = [json.loads(line) for line in open(path)]
    return rows[:limit] if limit else rows


def generate(model_id: str, rows: list[dict], batch: int) -> dict[str, str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from partial_credit.task import prompt_messages

    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
                                                 device_map="cuda").eval()
    texts = [tok.apply_chat_template(prompt_messages(r["claim"], r["sentences"]), tokenize=False,
                                     add_generation_prompt=True) for r in rows]
    order = sorted(range(len(rows)), key=lambda i: len(texts[i]))  # similar lengths per batch: less padding
    out: dict[str, str] = {}
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                 pad_token_id=tok.pad_token_id or tok.eos_token_id)
        for i, g in zip(idx, gen[:, enc["input_ids"].shape[1]:]):
            out[rows[i]["id"]] = tok.decode(g, skip_special_tokens=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF model id (base: Qwen/Qwen3-4B-Instruct-2507)")
    ap.add_argument("--split", default="claim_test")
    ap.add_argument("--out", default="/tmp/pc_eval")
    ap.add_argument("--seed", type=int, default=0, help="bootstrap seed only")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    from partial_credit.metrics import score

    rows = load_rows(a.split, a.limit or None)
    t0 = time.time()
    preds = generate(a.model, rows, a.batch)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    name = a.model.replace("/", "__")
    (out / f"preds_{name}_{a.split}.jsonl").write_text(
        "".join(json.dumps({"id": i, "text": t}) + "\n" for i, t in preds.items()))
    res = score(rows, preds, seed=a.seed)
    keep = ("n", "false_assurance_rate", "supported_recall", "macro_f1", "accuracy", "parse_fail_rate", "fa_count",
            "supported_count", "macro_f1_ci95", "false_assurance_rate_ci95", "supported_recall_ci95", "confusion")
    line = {"model": a.model, "split": a.split, "decoding": "greedy", "seed": a.seed,
            "minutes": round((time.time() - t0) / 60, 1), **{k: res[k] for k in keep}}
    (out / f"metrics_{name}_{a.split}.json").write_text(json.dumps(line, indent=1))
    print(json.dumps(line))


if __name__ == "__main__":
    main()
