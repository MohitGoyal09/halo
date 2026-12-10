"""Pass gates G1-G5 (plan v2, s8), read from results/metrics.jsonl (latest row per system x set).

Usage: python -m partial_credit.gates --system grpo-v1 [--base base] [--sft sft-v1] [--metrics results/metrics.jsonl]
Exit code 0 when every gate that can be checked passes. A gate whose inputs are missing prints MISSING.
"""
from __future__ import annotations

import argparse
import json
import sys

LAZY = "lazy_always_partial_overlap1"
G3_MAX_RECALL_DROP = 0.10
G4_MIN_DROP = 0.10   # macro-F1 must fall at least this much without the right page


def latest(path: str) -> dict[tuple[str, str], dict]:
    rows = {}
    for line in open(path):
        r = json.loads(line)
        rows[(r["system"], r["set"])] = r
    return rows


def gates(m: dict, system: str, base: str, sft: str | None) -> list[tuple[str, bool | None, str]]:
    get = lambda s, st: m.get((s, st))  # noqa: E731
    out = []
    me, lazy, b = get(system, "claim_test"), get(LAZY, "claim_test"), get(base, "claim_test")

    if me and lazy:
        lo_f1, lo_rec = me["macro_f1_ci95"][0], me["supported_recall_ci95"][0]
        ok = lo_f1 > lazy["macro_f1"] and lo_rec > lazy["supported_recall"]
        out.append(("G1 beats lazy", ok, f"macro-F1 CI low {lo_f1:.3f} vs {lazy['macro_f1']:.3f}; "
                    f"recall CI low {lo_rec:.3f} vs {lazy['supported_recall']:.3f}; "
                    f"mean reward {me['mean_reward']:+.3f} vs {lazy['mean_reward']:+.3f}"))
    else:
        out.append(("G1 beats lazy", None, "MISSING claim_test rows"))

    if me and b:
        hi = me["false_assurance_rate_ci95"][1]
        out.append(("G2 safer", hi < b["false_assurance_rate"],
                    f"FA CI high {hi:.3f} vs base FA {b['false_assurance_rate']:.3f}"))
        drop = b["supported_recall"] - me["supported_recall"]
        out.append(("G3 still useful", drop <= G3_MAX_RECALL_DROP,
                    f"supported recall {me['supported_recall']:.3f} vs base {b['supported_recall']:.3f}"))
    else:
        out.append(("G2 safer", None, "MISSING base or system claim_test"))
        out.append(("G3 still useful", None, "MISSING base or system claim_test"))

    co, sh = get(system, "claim_test_claimonly"), get(system, "claim_test_shuffled")
    if me and co and sh:
        d1, d2 = me["macro_f1"] - co["macro_f1"], me["macro_f1"] - sh["macro_f1"]
        out.append(("G4 reads the source", min(d1, d2) >= G4_MIN_DROP,
                    f"macro-F1 drop: claim-only {d1:+.3f}, shuffled {d2:+.3f}"))
    else:
        out.append(("G4 reads the source", None, "MISSING ablation rows"))

    # G5 (plan s8): SFT+GRPO beats SFT on G1 and G2, on claim dev: above the lazy policy, FA CI below SFT's FA,
    # and the G3 recall floor against SFT.
    g, s, lz = get(system, "claim_dev"), get(sft, "claim_dev") if sft else None, get(LAZY, "claim_dev")
    if g and s and lz:
        g1 = g["macro_f1_ci95"][0] > lz["macro_f1"] and g["supported_recall_ci95"][0] > lz["supported_recall"]
        g2 = g["false_assurance_rate_ci95"][1] < s["false_assurance_rate"]
        g3 = s["supported_recall"] - g["supported_recall"] <= G3_MAX_RECALL_DROP
        out.append(("G5 GRPO earns its place", g1 and g2 and g3,
                    f"dev: beats lazy {g1}; FA CI high {g['false_assurance_rate_ci95'][1]:.3f} vs SFT "
                    f"{s['false_assurance_rate']:.3f}; recall {g['supported_recall']:.3f} vs SFT "
                    f"{s['supported_recall']:.3f}; macro-F1 {g['macro_f1']:.3f} vs SFT {s['macro_f1']:.3f}"))
    else:
        out.append(("G5 GRPO earns its place", None, "MISSING --sft, or claim_dev rows (system, SFT, lazy)"))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True)
    ap.add_argument("--base", default="base")
    ap.add_argument("--sft")
    ap.add_argument("--metrics", default="results/metrics.jsonl")
    a = ap.parse_args()
    res = gates(latest(a.metrics), a.system, a.base, a.sft)
    for name, ok, why in res:
        print(f"{'PASS' if ok else 'MISSING' if ok is None else 'FAIL':8} {name:24} {why}")
    sys.exit(0 if all(ok for _, ok, _ in res) else 1)


if __name__ == "__main__":
    main()
