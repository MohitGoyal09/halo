"""Frontier baselines through any OpenAI-compatible chat API, same prompt as the model.

Providers (pick with --provider; the key is read from the named environment variable, never from the command line):
  openrouter  https://openrouter.ai/api/v1                         OPENROUTER_API_KEY   e.g. openai/gpt-5.6-terra
  gemini      https://generativelanguage.googleapis.com/v1beta/openai  GEMINI_API_KEY  e.g. gemini-4-carbon
  openai      https://api.openai.com/v1                            OPENAI_API_KEY       e.g. gpt-5.6-terra
  deepseek    https://api.deepseek.com/v1                          DEEPSEEK_API_KEY     e.g. deepseek-chat

Usage: OPENROUTER_API_KEY=... python -m partial_credit.openrouter_baseline \
          --model <openrouter model id> --eval data/eval_claim_test.jsonl --out results/preds_<name>_claim_test.jsonl
Resumable: skips ids already in --out. A failed call is NOT written (rerun to retry it), so an API error is never
scored as a wrong answer; metrics.py reports missing_preds. Each row records the model, the provider that served it
and the UTC date (plan v2, s11: cached outputs with model id and date).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from partial_credit.task import prompt_messages

PROVIDERS = {
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY"),
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "deepseek": ("https://api.deepseek.com/v1", "DEEPSEEK_API_KEY"),
}
PROVIDER = "openrouter"  # set by main(); call() reads it, so reader_pilot keeps working unchanged


def call(model: str, messages: list[dict], retries: int = 4, max_tokens: int = 300) -> dict | None:
    """{"text", "provider", "model"} of one completion, or None when every retry failed."""
    base, key_env = PROVIDERS[PROVIDER]
    payload = {"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens}
    if PROVIDER != "gemini":  # Gemini's OpenAI-compatible endpoint rejects some extra fields
        payload["seed"] = 0
    req = urllib.request.Request(f"{base}/chat/completions", data=json.dumps(payload).encode(), headers={
        "Authorization": f"Bearer {os.environ[key_env]}", "Content-Type": "application/json"})
    for i in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                d = json.load(r)
            text = d["choices"][0]["message"].get("content") or ""
            if not text.strip():  # e.g. a reasoning model that spent max_tokens thinking: retry, never score ""
                raise ValueError(f"empty content, finish_reason={d['choices'][0].get('finish_reason')}")
            return {"text": text, "provider": d.get("provider") or PROVIDER, "model": d.get("model"),
                    "usage": d.get("usage"), "finish_reason": d["choices"][0].get("finish_reason")}
        except Exception as exc:  # noqa: BLE001
            print(f"call failed ({i + 1}/{retries}): {str(exc)[:120]}", flush=True)
            time.sleep(2 ** i)
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=300)
    ap.add_argument("--provider", choices=sorted(PROVIDERS), default="openrouter")
    ap.add_argument("--fewshot", action="store_true", help="insert the 3 fixed training examples (fewshot.py)")
    a = ap.parse_args()
    global PROVIDER
    PROVIDER = a.provider
    if not os.environ.get(PROVIDERS[PROVIDER][1]):
        raise SystemExit(f"set {PROVIDERS[PROVIDER][1]} (in .env) for --provider {PROVIDER}")
    out = Path(a.out)
    done = {json.loads(l)["id"] for l in out.open()} if out.exists() else set()
    todo = [e for e in map(json.loads, open(a.eval)) if e["id"] not in done]
    with out.open("a") as f, ThreadPoolExecutor(a.workers) as ex:
        from partial_credit.fewshot import examples
        shots = examples() if a.fewshot else []
        msgs = lambda e: (lambda m: [m[0], *shots, m[1]])(prompt_messages(e["claim"], e["sentences"]))  # noqa: E731
        futs = {ex.submit(call, a.model, msgs(e), 4, a.max_tokens): e
                for e in todo}
        failed = 0
        for fut, e in futs.items():
            res = fut.result()
            if res is None:
                failed += 1
                continue
            f.write(json.dumps({"id": e["id"], "text": res["text"], "requested_model": a.model,
                                "served_model": res["model"], "provider": res["provider"], "max_tokens": a.max_tokens,
                                "usage": res["usage"], "finish_reason": res["finish_reason"],
                                "date": dt.datetime.now(dt.UTC).isoformat(timespec="seconds")}) + "\n")
            f.flush()
    print(f"wrote {len(todo) - failed} preds to {out}; {failed} failed (rerun to retry)")


if __name__ == "__main__":
    main()
