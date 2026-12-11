"""Out-of-distribution eval from the False Assurance human-gold set (50 Community Notes claim-page pairs).

Usage:
  # Preferred: page texts already cached locally ({"noteId","url","text"} per line)
  python -m partial_credit.build_fa_ood --fa path/to/false-assurance-data  (doi:10.5281/zenodo.24272376) --pages pages.jsonl --out data
  # Fallback: fetch with Firecrawl (FIRECRAWL_API_KEY), wayback items via archive.org snapshot at note time
  python -m partial_credit.build_fa_ood --fa path/to/false-assurance-data  (doi:10.5281/zenodo.24272376) --out data
Writes data/eval_fa_gold.jsonl (no gold evidence ids: label metrics only) and data/fa_pages.jsonl (cache).
VERIFY the Firecrawl endpoint and response shape against their docs before the first run.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import urllib.parse
import urllib.request
from pathlib import Path

from partial_credit.task import SPLITTER_VERSION, cap_sentences, split_sentences

LABEL_MAP = {"supports": "supported", "partial": "partially_supported", "silent": "not_supported"}
FIRECRAWL = os.environ.get("FIRECRAWL_BASE", "https://api.firecrawl.dev/v2") + "/scrape"


def note_ms(note_id: str) -> int:
    return (int(note_id) >> 22) + 1288834974657  # X snowflake epoch


def wayback_url(url: str, note_id: str) -> str | None:
    import datetime as dt
    ts = dt.datetime.fromtimestamp(note_ms(note_id) / 1000, dt.UTC).strftime("%Y%m%d%H%M%S")
    q = urllib.parse.urlencode({"url": url, "timestamp": ts})
    with urllib.request.urlopen(f"https://archive.org/wayback/available?{q}", timeout=60) as r:
        snap = json.load(r).get("archived_snapshots", {}).get("closest")
    if not snap or not snap.get("available"):
        return None
    return re.sub(r"/web/(\d+)/", r"/web/\1id_/", snap["url"])


def firecrawl(url: str) -> str:
    body = json.dumps({"url": url, "formats": ["markdown"], "onlyMainContent": True}).encode()
    req = urllib.request.Request(FIRECRAWL, data=body, headers={
        "Authorization": f"Bearer {os.environ['FIRECRAWL_API_KEY']}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)["data"]["markdown"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fa", type=Path, required=True)
    ap.add_argument("--pages", type=Path)
    ap.add_argument("--out", type=Path, default=Path("data"))
    a = ap.parse_args()
    proc = a.fa / "data" / "processed"
    claims = {r["noteId"]: r["claim"] for r in csv.DictReader((proc / "claims.csv").open())}
    gold = list(csv.DictReader((proc / "gold" / "gold_support.csv").open()))
    post = {r["noteId"]: r["tweetId"] for r in csv.DictReader((proc / "sample_notes.csv").open())}
    # Both labellers' raw labels: the OOD numbers are also reported under the other labeller's version (plan v2, s5)
    raw: dict[str, set[str]] = {}
    for who in ("ananya", "mohit"):
        for r in csv.DictReader((proc / "gold" / f"gold_labels_{who}.csv").open()):
            raw.setdefault(r["item"], set()).add(r["label"])

    cache_path = a.out / "fa_pages.jsonl"
    cache: dict[tuple[str, str], str] = {}
    for p in [a.pages, cache_path]:
        if p and p.exists():
            for r in map(json.loads, p.open()):
                cache[(r["noteId"], r["url"])] = r["text"]

    rows, skipped = [], []
    with cache_path.open("a") as cf:
        for g in gold:
            k = (g["noteId"], g["url"])
            if k not in cache:
                try:
                    target = wayback_url(g["url"], g["noteId"]) if g["source"] == "wayback" else g["url"]
                    if not target:
                        skipped.append((g["item"], "no snapshot")); continue
                    cache[k] = firecrawl(target)
                    cf.write(json.dumps({"noteId": k[0], "url": k[1], "text": cache[k]}) + "\n")
                except Exception as exc:  # noqa: BLE001
                    skipped.append((g["item"], str(exc)[:80])); continue
            full = split_sentences(cache[k])
            sents = cap_sentences(full)
            claim = claims[g["noteId"]]
            truncated = len(sents) < len(full)
            other = sorted(raw.get(g["item"], set()) - {g["gold"]})
            rows.append({"id": f"fa-{g['item']}", "claim": claim, "sentences": sents,
                         "label": LABEL_MAP[g["gold"]], "gold_sets": [], "truncated": truncated,
                         "splitter": SPLITTER_VERSION, "note_id": g["noteId"], "group": post[g["noteId"]],
                         "ai_note": g["ai"] == "True",
                         "label_alt": LABEL_MAP[other[0]] if other else LABEL_MAP[g["gold"]]})
    with (a.out / "eval_fa_gold.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} rows, truncated {sum(r['truncated'] for r in rows)}, skipped {skipped}")


if __name__ == "__main__":
    main()
