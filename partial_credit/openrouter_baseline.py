"""Frontier baselines through OpenRouter, same prompt as the model.

Usage: OPENROUTER_API_KEY=... python -m partial_credit.openrouter_baseline \
          --model <openrouter model id> --eval data/eval_claim_test.jsonl --out results/preds_<name>_claim_test.jsonl
Resumable: skips ids already in --out.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from partial_credit.task import prompt_messages

URL = "https://openrouter.ai/api/v1/chat/completions"


def call(model: str, messages: list[dict], retries: int = 4) -> str:
    body = json.dumps({"model": model, "messages": messages, "temperature": 0, "max_tokens": 300}).encode()
    req = urllib.request.Request(URL, data=body, headers={
        "Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}", "Content-Type": "application/json"})
    for i in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)["choices"][0]["message"]["content"] or ""
        except Exception as exc:  # noqa: BLE001
            if i == retries - 1:
                return f"ERROR: {exc}"
            time.sleep(2 ** i)
    return ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    out = Path(a.out)
    done = {json.loads(l)["id"] for l in out.open()} if out.exists() else set()
    todo = [e for e in map(json.loads, open(a.eval)) if e["id"] not in done]
    with out.open("a") as f, ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(call, a.model, prompt_messages(e["claim"], e["sentences"])): e for e in todo}
        for fut, e in futs.items():
            f.write(json.dumps({"id": e["id"], "text": fut.result()}) + "\n")
            f.flush()
    print(f"wrote {len(todo)} preds to {out}")


if __name__ == "__main__":
    main()
