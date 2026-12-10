"""Markdown table from results/metrics.jsonl (latest row per system x set). For the writeup."""
import json

rows = {}
for r in map(json.loads, open("results/metrics.jsonl")):
    rows[(r["system"], r["set"])] = r
sets = sorted({s for _, s in rows})
print("| system | " + " | ".join(f"{s} acc / FA rate" for s in sets) + " |")
print("|---|" + "---|" * len(sets))
for system in sorted({s for s, _ in rows}):
    cells = []
    for s in sets:
        r = rows.get((system, s))
        fa = "n/a" if not r or r["false_assurance_rate"] is None else f"{r['false_assurance_rate']:.2f}"
        cells.append("" if not r else f"{r['accuracy']:.2f} / {fa}")
    print(f"| {system} | " + " | ".join(cells) + " |")
