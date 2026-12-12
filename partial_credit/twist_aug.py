"""P14: twisted-claim rows from WiCE TRAIN supported claims (gemini-3.8-flash), appended to the plain SFT data.

  GEMINI_API_KEY=... python -m partial_credit.twist_aug --out data/sft_train_twist.jsonl
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import partial_credit.openrouter_baseline as ob
from partial_credit.task import SYSTEM, render_answer, render_user

KINDS = ["reverse its meaning", "swap one concept or named entity for a different one", "change one number or date"]
PROMPT = ("Rewrite the claim below so that exactly one fact changes and the claim becomes false: {kind}. Keep the rest "
          "of the wording, the style and the length. Output only the rewritten claim, nothing else.\n\nClaim: {claim}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=450)
    a = ap.parse_args()
    ob.PROVIDER = "gemini"
    sup = [json.loads(l) for l in open("data/grpo_prompts.jsonl")]
    sup = sorted((r for r in sup if r["label"] == "supported"), key=lambda r: r["id"])[: a.limit]

    def twist(i_r):
        i, r = i_r
        res = ob.call("gemini-3.8-flash", [{"role": "user", "content": PROMPT.format(kind=KINDS[i % 3], claim=r["claim"])}],
                      max_tokens=512)
        t = (res or {}).get("text", "").strip().strip('"')
        ok = t and t != r["claim"] and len(t) < 1.5 * len(r["claim"])
        return (r, t, KINDS[i % 3]) if ok else None

    with ThreadPoolExecutor(8) as ex:
        got = [x for x in ex.map(twist, enumerate(sup)) if x]
    base = Path("data/sft_train.jsonl").read_text()
    rows = [{"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": render_user(t, r["sentences"])},
                          {"role": "assistant", "content": render_answer("not_supported", [])}]} for r, t, _ in got]
    Path(a.out).write_text(base + "".join(json.dumps(x) + "\n" for x in rows))
    Path("results/paper/p14_twists.jsonl").write_text("".join(json.dumps({"id": r["id"], "kind": k, "original": r["claim"], "twisted": t}) + "\n" for r, t, k in got))
    print(f"kept {len(got)} of {len(sup)} twists; wrote {a.out}")


if __name__ == "__main__":
    main()
