"""Task format shared by SFT data, GRPO data, inference and eval. Single source of truth."""
from __future__ import annotations

import json
import re

LABELS = ("supported", "partially_supported", "not_supported")

# Chosen by prompt search on claim dev only (autoresearch, 2 rounds, 8 prompts; .autoresearch/pc).
SYSTEM = "You check whether a source supports a claim. Read the numbered source sentences. Answer with JSON only: {\"label\": L, \"evidence\": [ids]}. L is \"supported\" if the sentences support every part of the claim, \"partially_supported\" if they support some parts but not all, \"not_supported\" if they support none of it. evidence lists the ids of the sentences you relied on (empty for not_supported). Saying \"supported\" when part of the claim is missing from the source is the worst mistake. Example: claim \"Ann won the 2004 race in Oslo.\" Sentences: [0] Ann won the race. [1] It took place in Oslo. Answer: {\"label\": \"partially_supported\", \"evidence\": [0, 1]} (the year is missing). The evidence list holds at most 3 sentence ids, written as plain numbers such as [4, 9], and only sentences that state part of the claim; never list a run of many sentences."

MAX_PAGE_CHARS = 20_000  # page text; with ids and prompt about 6k tokens, under max_length 8192
MAX_EVIDENCE_IDS = 8
SPLITTER_VERSION = "1"
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"“(])")


def render_user(claim: str, sentences: list[str]) -> str:
    body = "\n".join(f"[{i}] {s}" for i, s in enumerate(sentences))
    return f"Claim: {claim}\n\nSource sentences:\n{body}\n\nJSON:"


def prompt_messages(claim: str, sentences: list[str]) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": render_user(claim, sentences)},
    ]


def render_answer(label: str, evidence: list[int]) -> str:
    if label not in LABELS:
        raise ValueError(f"label {label!r} is not one of {LABELS}")
    ev = [] if label == "not_supported" else sorted({int(i) for i in evidence})
    if len(ev) > MAX_EVIDENCE_IDS:
        raise ValueError(f"{len(ev)} evidence ids exceed MAX_EVIDENCE_IDS={MAX_EVIDENCE_IDS}: the parser rejects it")
    return json.dumps({"label": label, "evidence": ev})


def split_sentences(text: str) -> list[str]:
    """The one sentence splitter for page text we fetch (OOD and fresh items); WiCE ships its own sentences.

    Strips markdown images and link targets, drops lines under 3 characters, splits on sentence-final
    punctuation. Changing it changes every sentence id: bump SPLITTER_VERSION and rebuild the sets it made.
    """
    out: list[str] = []
    for line in text.splitlines():
        line = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", line)        # images
        line = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", line)    # links -> text
        line = line.strip(" #*>-\t")
        if len(line) < 3:
            continue
        out.extend(s.strip() for s in _SENTENCE_END.split(line) if s.strip())
    return out


def cap_sentences(sentences: list[str], max_chars: int = MAX_PAGE_CHARS) -> list[str]:
    """Longest prefix of whole sentences whose page text (joined by newlines) fits in max_chars."""
    total = 0
    for i, s in enumerate(sentences):
        total += len(s) + (1 if i else 0)
        if total > max_chars:
            return sentences[:i]
    return list(sentences)


def is_evidence_cut(gold_sets: list[list[int]], n_kept: int) -> bool:
    """True when a gold evidence sentence lies past the cap, so the model cannot see it."""
    return any(i >= n_kept for g in gold_sets for i in g)


_FENCED = re.compile(r"```(?:json)?[ \t]*\n(.*?)\n[ \t]*```", re.S)


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict:
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate key")
    return dict(pairs)


def parse_answer(text: str, n_sentences: int) -> dict | None:
    """Strict parser: the answer, or None when it breaks any rule.

    Accepted: one JSON object, optionally inside a single code fence, with surrounding whitespace only. It has
    exactly the keys "label" and "evidence", no duplicate key; label is one of LABELS, exact case; evidence is a
    list of at most MAX_EVIDENCE_IDS unique integers (not booleans) in [0, n_sentences).
    """
    body = (text or "").strip()
    fenced = _FENCED.fullmatch(body)
    if fenced:
        body = fenced.group(1).strip()
    if not body.startswith("{"):
        return None
    try:
        obj = json.loads(body, object_pairs_hook=_reject_duplicate_keys)
    except ValueError:  # JSONDecodeError, a duplicate key, or trailing text
        return None
    if not isinstance(obj, dict) or set(obj) != {"label", "evidence"}:
        return None
    label, ev = obj["label"], obj["evidence"]
    if label not in LABELS or not isinstance(ev, list) or len(ev) > MAX_EVIDENCE_IDS:
        return None
    if not all(type(i) is int and 0 <= i < n_sentences for i in ev) or len(set(ev)) != len(ev):
        return None
    return {"label": label, "evidence": sorted(ev)}


def evidence_f1(pred: list[int], gold_sets: list[list[int]]) -> float | None:
    """Best F1 over WiCE's alternative supporting sets. None when gold has no evidence."""
    gold_sets = [g for g in gold_sets if g]
    if not gold_sets:
        return None
    p = set(pred)
    best = 0.0
    for g in gold_sets:
        g = set(g)
        tp = len(p & g)
        if tp == 0:
            continue
        prec, rec = tp / len(p), tp / len(g)
        best = max(best, 2 * prec * rec / (prec + rec))
    return best
