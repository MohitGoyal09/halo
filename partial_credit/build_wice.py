"""Build SFT, GRPO and eval JSONL from WiCE (plan v2, sections 3 and 5).

Usage: python -m partial_credit.build_wice --wice path/to/wice --out data
Needs tokenizers and huggingface_hub: rows over the configs' token budgets are dropped here, logged, rather than
dropped silently by Halo's SFT or left-truncated (losing the claim) by its offline GRPO.
Writes:
  data/sft_train.jsonl   {"messages": [...]}           claim + subclaim train
  data/sft_dev.jsonl     same format, claim dev
  data/grpo_prompts.jsonl  eval-format rows, claim train only (matches the claim-level test)
  data/eval_{level}_{split}.jsonl  {"id","claim","sentences","label","gold_sets","evidence_cut","n_sentences_full"}
  data/drop_log.jsonl    one row per dropped row: {"id","output","reason"[,"tokens"]}
  data/build_stats.json
Every page is capped at MAX_PAGE_CHARS; evidence_cut marks a row whose gold evidence fell past the cap.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import yaml
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from partial_credit.task import (
    MAX_EVIDENCE_IDS,
    cap_sentences,
    is_evidence_cut,
    prompt_messages,
    render_answer,
)


def load(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.open()]


def key(claim: str) -> str:
    return hashlib.sha1(" ".join(claim.lower().split()).encode()).hexdigest()


def to_eval(row: dict, level: str, split: str) -> dict:
    sentences = cap_sentences(row["evidence"])
    return {
        "id": f"wice-{level}-{split}-{row['meta']['id']}",
        "claim": row["claim"],
        "sentences": sentences,
        "label": row["label"],
        "gold_sets": row["supporting_sentences"],
        "evidence_cut": is_evidence_cut(row["supporting_sentences"], len(sentences)),
        "n_sentences_full": len(row["evidence"]),
    }


def load_tokenizer(model: str) -> Tokenizer:
    return Tokenizer.from_file(hf_hub_download(model, "tokenizer.json"))


def chat_tokens(tok: Tokenizer, messages: list[dict], add_generation_prompt: bool) -> int:
    """Token count of messages in Qwen's ChatML, the template of the model this project trains."""
    text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
    if add_generation_prompt:
        text += "<|im_start|>assistant\n"
    return len(tok.encode(text).ids)


def sft_evidence(e: dict) -> list[int] | None:
    """The smallest gold set the model can see in full and the parser accepts (the prompt asks for at most 3
    ids; 97% of targets fit); None when there is none."""
    if e["label"] == "not_supported":
        return []
    n = len(e["sentences"])
    ok = [sorted(set(g)) for g in e["gold_sets"] if g and len(set(g)) <= MAX_EVIDENCE_IDS and max(g) < n]
    return min(ok, key=len) if ok else None


def to_sft(e: dict, evidence: list[int]) -> dict:
    return {"messages": prompt_messages(e["claim"], e["sentences"]) + [
        {"role": "assistant", "content": render_answer(e["label"], evidence)}]}


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wice", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--sft-config", type=Path, default=Path("configs/sft.yaml"))
    ap.add_argument("--grpo-config", type=Path, default=Path("configs/grpo_offline.yaml"))
    a = ap.parse_args()
    sft_cfg = yaml.safe_load(a.sft_config.read_text())
    sft_budget = sft_cfg["max_length"]
    grpo_budget = yaml.safe_load(a.grpo_config.read_text())["max_prompt_length"]
    tok = load_tokenizer(sft_cfg["model_name_or_path"])
    a.out.mkdir(parents=True, exist_ok=True)
    root = a.wice / "data" / "entailment_retrieval"

    stats: dict = {}
    splits: dict[tuple[str, str], list[dict]] = {}
    for level in ("claim", "subclaim"):
        for split in ("train", "dev", "test"):
            rows = [to_eval(r, level, split) for r in load(root / level / f"{split}.jsonl")]
            splits[(level, split)] = rows
            stats[f"{level}_{split}"] = {
                "rows": len(rows),
                "evidence_cut": sum(e["evidence_cut"] for e in rows),
                "labels": dict(Counter(e["label"] for e in rows)),
            }

    drops: list[dict] = []
    held = {key(e["claim"]) for (_, sp), es in splits.items() if sp != "train" for e in es}
    train: dict[str, list[dict]] = {}
    for level in ("claim", "subclaim"):
        train[level] = []
        for e in splits[(level, "train")]:
            if key(e["claim"]) in held:
                drops.append({"id": e["id"], "output": "sft_train,grpo_prompts",
                              "reason": "claim text also in a dev or test set"})
            else:
                train[level].append(e)

    def sft_rows(es: list[dict], output: str) -> list[dict]:
        out = []
        for e in es:
            ev = sft_evidence(e)
            if ev is None:
                why = "evidence_cut" if e["evidence_cut"] else f"every gold set has over {MAX_EVIDENCE_IDS} ids"
                drops.append({"id": e["id"], "output": output, "reason": f"no usable gold set for the target: {why}"})
                continue
            row = to_sft(e, ev)
            n = chat_tokens(tok, row["messages"], add_generation_prompt=False)
            if n > sft_budget:
                drops.append({"id": e["id"], "output": output,
                              "reason": f"over the SFT max_length {sft_budget} tokens", "tokens": n})
                continue
            out.append(row)
        return out

    def grpo_rows(es: list[dict]) -> list[dict]:
        out = []
        for e in es:
            n = chat_tokens(tok, prompt_messages(e["claim"], e["sentences"]), add_generation_prompt=True)
            if n > grpo_budget:
                drops.append({"id": e["id"], "output": "grpo_prompts",
                              "reason": f"over the GRPO max_prompt_length {grpo_budget} tokens", "tokens": n})
                continue
            out.append(e)
        return out

    sft_train = sft_rows(train["claim"] + train["subclaim"], "sft_train")
    sft_dev = sft_rows(splits[("claim", "dev")], "sft_dev")
    write_jsonl(a.out / "sft_train.jsonl", sft_train)
    write_jsonl(a.out / "sft_dev.jsonl", sft_dev)
    grpo = grpo_rows(train["claim"])
    write_jsonl(a.out / "grpo_prompts.jsonl", grpo)
    for (level, split), es in splits.items():
        if split != "train":
            write_jsonl(a.out / f"eval_{level}_{split}.jsonl", es)
    write_jsonl(a.out / "drop_log.jsonl", drops)

    stats["sft_train"] = len(sft_train)
    stats["sft_dev"] = len(sft_dev)
    stats["grpo_prompts"] = len(grpo)
    stats["grpo_prompt_labels"] = dict(Counter(e["label"] for e in grpo))
    stats["dropped"] = dict(Counter(f"{d['output']}: {d['reason']}" for d in drops))
    (a.out / "build_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
