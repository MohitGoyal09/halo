"""Task format shared by SFT data, GRPO data, inference and eval. Single source of truth."""
from __future__ import annotations

import json
import re

LABELS = ("supported", "partially_supported", "not_supported")

# Chosen by prompt search on claim dev only (autoresearch, 2 rounds, 8 prompts; .autoresearch/pc).
SYSTEM = "You check whether a source supports a claim. Read the numbered source sentences. Answer with JSON only: {\"label\": L, \"evidence\": [ids]}. L is \"supported\" if the sentences support every part of the claim, \"partially_supported\" if they support some parts but not all, \"not_supported\" if they support none of it. evidence lists the ids of the sentences you relied on (empty for not_supported). Saying \"supported\" when part of the claim is missing from the source is the worst mistake. Example: claim \"Ann won the 2004 race in Oslo.\" Sentences: [0] Ann won the race. [1] It took place in Oslo. Answer: {\"label\": \"partially_supported\", \"evidence\": [0, 1]} (the year is missing). The evidence list holds at most 3 sentence ids, written as plain numbers such as [4, 9], and only sentences that state part of the claim; never list a run of many sentences."

MAX_PAGE_CHARS = 20_000  # page text; with ids and prompt about 6k tokens, under max_length 8192
MAX_EVIDENCE_IDS = 8
MAX_CHECKS = 8
# Round 2, C6: the model checks each fact of the claim before the final label (targets built from WiCE subclaims).
SYSTEM_STRUCTURED = (
    "You check whether a source supports a claim. Read the numbered source sentences. First split the claim into "
    "its facts and check each one against the sentences, then give the final label. Answer with JSON only: "
    "{\"checks\": [{\"fact\": F, \"label\": L, \"evidence\": [ids]}, ...], \"label\": L, \"evidence\": [ids]}. "
    "For each fact, L is \"supported\" if the sentences state it, \"partially_supported\" if they state only part "
    "of it, \"not_supported\" if they do not state it; a fact that is only implied or similar is not stated. The "
    "final label is \"supported\" if every fact is supported, \"not_supported\" if no fact is supported at all, "
    "otherwise \"partially_supported\". The final evidence lists the ids of the sentences behind the supported "
    "facts, at most 8 plain numbers.")
SPLITTER_VERSION = "1"
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"“(])")


def render_user(claim: str, sentences: list[str]) -> str:
    body = "\n".join(f"[{i}] {s}" for i, s in enumerate(sentences))
    return f"Claim: {claim}\n\nSource sentences:\n{body}\n\nJSON:"


def prompt_messages(claim: str, sentences: list[str], structured: bool = False) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_STRUCTURED if structured else SYSTEM},
        {"role": "user", "content": render_user(claim, sentences)},
    ]


def render_structured(checks: list[dict], label: str, evidence: list[int]) -> str:
    """C6 target: per-fact checks, then the final answer (same label/evidence rules as render_answer)."""
    final = json.loads(render_answer(label, evidence))
    return json.dumps({"checks": [{"fact": c["fact"], "label": c["label"], "evidence": sorted(set(c["evidence"]))}
                                  for c in checks], **final})


def _valid_ids(ev, n_sentences: int) -> bool:
    return (isinstance(ev, list) and len(ev) <= MAX_EVIDENCE_IDS and len(set(ev)) == len(ev)
            and all(type(i) is int and 0 <= i < n_sentences for i in ev))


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


_EMPTY_THINK = re.compile(r"\A<think>\s*</think>")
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
    # Hybrid Qwen3 chat templates (e.g. Qwen3-8B) open every answer with an EMPTY think block; it carries no
    # content, so it is dropped. A non-empty think block still fails (no hidden text before the answer).
    body = _EMPTY_THINK.sub("", (text or "").strip(), count=1).strip()
    fenced = _FENCED.fullmatch(body)
    if fenced:
        body = fenced.group(1).strip()
    if not body.startswith("{"):
        return None
    try:
        obj = json.loads(body, object_pairs_hook=_reject_duplicate_keys)
    except ValueError:  # JSONDecodeError, a duplicate key, or trailing text
        return None
    if not isinstance(obj, dict) or set(obj) not in ({"label", "evidence"}, {"checks", "label", "evidence"}):
        return None
    label, ev = obj["label"], obj["evidence"]
    if label not in LABELS or not _valid_ids(ev, n_sentences):
        return None
    out = {"label": label, "evidence": sorted(ev)}
    if "checks" in obj:  # C6 structured answer: every check must be well formed too
        cs = obj["checks"]
        if not isinstance(cs, list) or not 1 <= len(cs) <= MAX_CHECKS:
            return None
        for c in cs:
            if (not isinstance(c, dict) or set(c) != {"fact", "label", "evidence"} or not isinstance(c["fact"], str)
                    or c["label"] not in LABELS or not _valid_ids(c["evidence"], n_sentences)):
                return None
        out["checks"] = [{"fact": c["fact"], "label": c["label"], "evidence": sorted(c["evidence"])} for c in cs]
    return out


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
