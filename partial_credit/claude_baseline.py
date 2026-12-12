"""Claude baselines with the official Anthropic SDK, same task prompt as our models.

    ANTHROPIC_API_KEY=... python -m partial_credit.claude_baseline --model claude-opus-5-5 \
        --eval data/eval_claim_test.jsonl --out results/preds_claude-opus-5-5_claim_test.jsonl

Current Claude models always think and reject sampling parameters, so depth is set with output_config.effort.
A refusal (stop_reason "refusal") is written as an empty answer and scored as wrong: it is what the model did.
No server-side fallback, which would quietly answer with a different model. API errors are not written (rerun to
retry); the run is resumable.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anthropic

from partial_credit.task import SYSTEM, render_user


def classify(client: anthropic.Anthropic, model: str, effort: str, row: dict, shots: list[dict] | None = None) -> dict | None:
    try:
        resp = client.messages.create(
            model=model,
            max_tokens=16000,
            system=SYSTEM,
            output_config={"effort": effort},
            messages=(shots or []) + [{"role": "user", "content": render_user(row["claim"], row["sentences"])}],
        )
    except (anthropic.RateLimitError, anthropic.APIConnectionError, anthropic.InternalServerError) as e:
        print("retryable error, not written:", type(e).__name__, flush=True)
        return None
    except anthropic.APIStatusError as e:
        print("API error, not written:", e.status_code, str(e.message)[:120], flush=True)
        return None
    text = "".join(b.text for b in resp.content if b.type == "text")
    return {"id": row["id"], "text": text, "stop_reason": resp.stop_reason, "served_model": resp.model,
            "requested_model": model, "effort": effort, "input_tokens": resp.usage.input_tokens,
            "output_tokens": resp.usage.output_tokens,
            "date": dt.datetime.now(dt.UTC).isoformat(timespec="seconds")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--fewshot", action="store_true", help="prepend the 3 fixed training examples (fewshot.py)")
    a = ap.parse_args()
    from partial_credit.fewshot import examples
    shots = examples() if a.fewshot else None
    client = anthropic.Anthropic(max_retries=6)
    out = Path(a.out)
    done = {json.loads(line)["id"] for line in out.open()} if out.exists() else set()
    todo = [r for r in map(json.loads, open(a.eval)) if r["id"] not in done]
    written = refusals = 0
    with out.open("a") as f, ThreadPoolExecutor(a.workers) as ex:
        for res in ex.map(lambda r: classify(client, a.model, a.effort, r, shots), todo):
            if res is None:
                continue
            refusals += res["stop_reason"] == "refusal"
            f.write(json.dumps(res) + "\n")
            f.flush()
            written += 1
    print(f"wrote {written}/{len(todo)} to {out}; refusals {refusals}")


if __name__ == "__main__":
    main()
