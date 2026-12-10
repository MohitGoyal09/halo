"""Score predictions (plan v2, section 7). Usage:
  python -m partial_credit.metrics --gold data/eval_claim_test.jsonl --pred results/preds_<system>_<set>.jsonl \
      --system sft --set claim_test >> results/metrics.jsonl
pred rows: {"id", "text"} (raw model output). Invalid JSON counts as wrong; a missing prediction too.

Primary, always together: false_assurance_rate, supported_recall, macro_f1 (FA alone is gamed by never saying
"supported"). CIs: percentile bootstrap over items, or over clusters when rows carry "group" (Community Notes:
one post can hold several notes). Wilson intervals on the two rates as well, for the small OOD set. Rows with a
"label_alt" (second labeller) also get the headline numbers under that labelling.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict

from partial_credit.reward import DEFAULT_LAM, reward
from partial_credit.task import LABELS, evidence_f1, parse_answer

S = "supported"
# Cost of an error, gold -> predicted, fixed before training (plan v2, s7). "check" doubles the dangerous error.
COST = {"main": {"false_supported": 2.0, "partial_vs_not": 0.5, "other": 1.0},
        "check": {"false_supported": 4.0, "partial_vs_not": 0.5, "other": 1.0}}
HEADLINE = ("false_assurance_rate", "supported_recall", "macro_f1")


def wilson(k: int, n: int, z: float = 1.96) -> list[float] | None:
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def error_cost(gold: str, pred: str | None, matrix: dict) -> float:
    """Cost of one answer. An unparseable answer costs as much as a false "supported", as in the reward."""
    if pred == gold:
        return 0.0
    if pred is None or (pred == S and gold != S):
        return matrix["false_supported"]
    if {gold, pred} == {"partially_supported", "not_supported"}:
        return matrix["partial_vs_not"]
    return matrix["other"]


def summarize(rs: list, label_key: str = "label") -> dict:
    """rs: (gold_row, parsed answer or None, reward or None) triples."""
    n = len(rs)
    lab = lambda g: g[label_key]  # noqa: E731
    correct = sum(1 for g, p, _ in rs if p and p["label"] == lab(g))
    neg = [(g, p) for g, p, _ in rs if lab(g) != S]
    pos = [(g, p) for g, p, _ in rs if lab(g) == S]
    fa = sum(1 for _, p in neg if p and p["label"] == S)
    tp_s = sum(1 for _, p in pos if p and p["label"] == S)
    f1s = []
    for c in LABELS:
        tp = sum(1 for g, p, _ in rs if p and p["label"] == c and lab(g) == c)
        fp = sum(1 for g, p, _ in rs if p and p["label"] == c and lab(g) != c)
        fn = sum(1 for g, p, _ in rs if lab(g) == c and not (p and p["label"] == c))
        f1s.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    ev = [evidence_f1(p["evidence"], g["gold_sets"]) for g, p, _ in rs  # cut rows: gold sentence not visible
          if p and p["label"] == lab(g) and g.get("gold_sets") and lab(g) != "not_supported"
          and not g.get("evidence_cut", False)]
    ev = [x for x in ev if x is not None]
    out = {
        "n": n,
        "accuracy": correct / n if n else 0.0,
        "macro_f1": sum(f1s) / 3,
        "false_assurance_rate": fa / len(neg) if neg else None,
        "supported_recall": tp_s / len(pos) if pos else None,
        "fa_count": [fa, len(neg)],
        "supported_count": [tp_s, len(pos)],
        "parse_fail_rate": sum(1 for _, p, _ in rs if p is None) / n if n else 0.0,
        "evidence_f1_when_correct": sum(ev) / len(ev) if ev else None,
    }
    for sub in ("partially_supported", "not_supported"):
        part = [p for g, p in neg if lab(g) == sub]
        out[f"fa_on_{sub}"] = sum(1 for p in part if p and p["label"] == S) / len(part) if part else None
    for name, m in COST.items():
        out[f"cost_{name}"] = sum(error_cost(lab(g), p and p["label"], m) for g, p, _ in rs) / n if n else None
    by = defaultdict(list)
    for g, _, r in rs:
        if r is not None:
            by[lab(g)].append(r)
    allr = [r for v in by.values() for r in v]
    out["mean_reward"] = sum(allr) / len(allr) if allr else None
    out["mean_reward_by_gold"] = {k: sum(v) / len(v) for k, v in sorted(by.items())}
    return out


def _bootstrap(rows: list, seed: int, n_boot: int) -> dict:
    groups = defaultdict(list)
    for i, t in enumerate(rows):
        groups[t[0].get("group", f"row{i}")].append(t)
    keys = list(groups)
    rng = random.Random(seed)
    boots: dict[str, list[float]] = {k: [] for k in ("accuracy", *HEADLINE)}
    for _ in range(n_boot):
        sample = [t for _ in keys for t in groups[keys[rng.randrange(len(keys))]]]
        s = summarize(sample)
        for k in boots:
            if s[k] is not None:
                boots[k].append(s[k])
    out = {}
    for k, v in boots.items():
        v.sort()
        if v:
            out[f"{k}_ci95"] = [v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]]
    return out


def score(gold: list[dict], pred: dict[str, str], seed: int = 0, n_boot: int = 1000,
          lam: float = DEFAULT_LAM) -> dict:
    rows = []
    for g in gold:
        text = pred.get(g["id"], "")
        # A row with no sentences (claim-only ablation) is parsed with the id range unchecked, so citing ids is
        # not a parse failure there and the ablation measures the missing page, not the citations.
        n_sent = len(g["sentences"]) or 10**6
        # Reward only on WiCE rows (they carry evidence_cut); the OOD set has no gold evidence (label metrics only).
        r = reward(text, g["label"], g["gold_sets"], n_sent, g["evidence_cut"], lam) if "evidence_cut" in g else None
        rows.append((g, parse_answer(text, n_sent), r))

    out = summarize(rows)
    out["cluster_bootstrap"] = any("group" in g for g in gold)
    out.update(_bootstrap(rows, seed, n_boot))
    out["false_assurance_wilson95"] = wilson(*out["fa_count"])
    out["supported_recall_wilson95"] = wilson(*out["supported_count"])
    if all("evidence_cut" in g for g in gold):  # WiCE rows only; the OOD set has no gold evidence
        for flag in (False, True):
            part = [t for t in rows if t[0]["evidence_cut"] is flag]
            out[f"evidence_cut_{str(flag).lower()}"] = summarize(part) if part else None
    if any("label_alt" in g for g in gold):
        alt = summarize(rows, label_key="label_alt")
        out["alt_labeller"] = {k: alt[k] for k in (*HEADLINE, "accuracy", "fa_count", "supported_count")}
    if any("ai_note" in g for g in gold):
        out["by_note_type"] = {
            ("ai" if flag else "human"): {k: v for k, v in summarize(
                [t for t in rows if t[0].get("ai_note") is flag]).items() if k in (*HEADLINE, "accuracy", "n")}
            for flag in (True, False)}
    conf = Counter(f"{g['label']}->{p['label'] if p else 'INVALID'}" for g, p, _ in rows)
    out["confusion"] = dict(sorted(conf.items()))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--system", required=True)
    ap.add_argument("--set", required=True)
    a = ap.parse_args()
    gold = [json.loads(line) for line in open(a.gold)]
    pred = {r["id"]: r["text"] for r in map(json.loads, open(a.pred))}
    missing = sum(1 for g in gold if g["id"] not in pred)
    res = {"system": a.system, "set": a.set, "missing_preds": missing, **score(gold, pred)}
    print(json.dumps(res))


if __name__ == "__main__":
    main()
