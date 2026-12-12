"""SciCiteVal (birdie0111/SciCiteVal on HF, CC BY 4.0) in our eval format (P12). Usage:
  python -m partial_credit.build_scicite --out data/eval_scicite.jsonl
Claim = citation context; sentences = cited evidence passage split into sentences; Correct -> supported,
Incorrect/Unrelated -> not_supported (scored in the 2-class view); twist category kept for error analysis.
"""
from __future__ import annotations

import argparse
import csv
import json
import re

from huggingface_hub import hf_hub_download

SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])|(?<=[.!?])(?=[A-Z][a-z])")
LABEL = {"Correct": "supported", "Incorrect": "not_supported", "Unrelated": "not_supported"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/eval_scicite.jsonl")
    a = ap.parse_args()
    path = hf_hub_download("birdie0111/SciCiteVal", "experiment_dataset.tsv", repo_type="dataset")
    rows = list(csv.DictReader(open(path), delimiter="\t"))
    with open(a.out, "w") as f:
        for i, r in enumerate(rows):
            sents = [s.strip() for s in SPLIT.split(r["Cited_content"].replace("\n", " ")) if s.strip()][:200]
            f.write(json.dumps({"id": f"scicite-{i:04d}", "claim": r["Citation_context"].strip(), "sentences": sents,
                                "label": LABEL[r["Label"]], "gold_sets": [], "source_label": r["Label"],
                                "twist": r["Twist_category"].strip()}) + "\n")
    print("wrote", len(rows), "rows to", a.out)


if __name__ == "__main__":
    main()
