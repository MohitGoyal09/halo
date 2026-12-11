import json
import sys

import pytest

from partial_credit import build_wice
from partial_credit.metrics import score
from partial_credit.reward import reward
from partial_credit.task import (
    cap_sentences,
    evidence_f1,
    is_evidence_cut,
    parse_answer,
    render_answer,
    split_sentences,
)

P, S, N = "partially_supported", "supported", "not_supported"
GOLD_SETS = [[1, 2]]
N_SENT = 10


def ans(label, evidence):
    return json.dumps({"label": label, "evidence": evidence})


VALID_PARTIAL = ans(P, [1, 2])

# Every output the strict parser must reject. Each costs -lam, the same as a false "supported" (plan v2, s4).
INVALID = {
    "empty string": "",
    "whitespace only": "  \n ",
    "prose": "The source partly supports the claim.",
    "duplicate key": '{"label": "partially_supported", "evidence": [1], "label": "supported"}',
    "duplicate key, same value": '{"label": "partially_supported", "label": "partially_supported", "evidence": [1]}',
    "extra key": '{"label": "partially_supported", "evidence": [1, 2], "confidence": 0.9}',
    "missing evidence": '{"label": "partially_supported"}',
    "missing label": '{"evidence": [1, 2]}',
    "wrong case": '{"label": "Partially_Supported", "evidence": [1, 2]}',
    "unknown label": '{"label": "partial", "evidence": [1, 2]}',
    "label as list": '{"label": ["partially_supported"], "evidence": [1, 2]}',
    "id out of range": ans(P, [1, N_SENT]),
    "negative id": ans(P, [-1, 2]),
    "duplicate ids": ans(P, [1, 1, 2]),
    "string id": '{"label": "partially_supported", "evidence": ["1", "2"]}',
    "float id": '{"label": "partially_supported", "evidence": [1.0, 2.0]}',
    "boolean id": '{"label": "partially_supported", "evidence": [true]}',
    "nine ids": ans(P, list(range(9))),
    "evidence not a list": '{"label": "partially_supported", "evidence": 1}',
    "evidence null": '{"label": "partially_supported", "evidence": null}',
    "two objects": VALID_PARTIAL + " " + ans(S, [1]),
    "leading text": "Answer: " + VALID_PARTIAL,
    "trailing text": VALID_PARTIAL + " Hope this helps.",
    "two code fences": f"```json\n{VALID_PARTIAL}\n```\n```json\n{VALID_PARTIAL}\n```",
    "unclosed fence": f"```json\n{VALID_PARTIAL}",
    "truncated json": '{"label": "partially_supported", "evidence": [1',
    "top-level array": '["partially_supported", [1, 2]]',
    "json null": "null",
}


@pytest.mark.parametrize("lam", [1.0, 2.0, 4.0])
@pytest.mark.parametrize("name", sorted(INVALID))
def test_invalid_output_costs_lam(name, lam):
    assert parse_answer(INVALID[name], N_SENT) is None
    assert reward(INVALID[name], P, GOLD_SETS, N_SENT, False, lam) == -lam
    false_assurance = reward(ans(S, [1]), P, GOLD_SETS, N_SENT, False, lam)
    assert reward(INVALID[name], P, GOLD_SETS, N_SENT, False, lam) <= false_assurance


# (completion, gold label, evidence_cut, reward at lam = 2): the documented rewards of plan v2, s4.
DOCUMENTED = {
    "perfect partial": (VALID_PARTIAL, P, False, 1.5),
    "perfect partial in json fence": (f"```json\n{VALID_PARTIAL}\n```", P, False, 1.5),
    "perfect partial in bare fence": (f"```\n{VALID_PARTIAL}\n```", P, False, 1.5),
    "perfect partial, whitespace around": (f"\n  {VALID_PARTIAL}\n", P, False, 1.5),
    "keys reversed, ids unsorted": ('{"evidence": [2, 1], "label": "partially_supported"}', P, False, 1.5),
    "half the evidence": (ans(P, [1]), P, False, 1 + 0.5 * (2 / 3)),
    "wrong evidence, right label": (ans(P, [7]), P, False, 1.0),
    "no evidence, right label": (ans(P, []), P, False, 1.0),
    "perfect supported": (ans(S, [1, 2]), S, False, 1.5),
    "evidence_cut: label only": (VALID_PARTIAL, P, True, 1.0),
    "evidence_cut: wrong evidence still 1": (ans(P, [7]), P, True, 1.0),
    "not_supported, no evidence": (ans(N, []), N, False, 1.5),
    "not_supported with evidence": (ans(N, [3]), N, False, 1.0),
    "false assurance on partial": (ans(S, [1, 2]), P, False, -2.0),
    "false assurance on not": (ans(S, [1]), N, False, -2.0),
    "partial on supported": (ans(P, [1, 2]), S, False, -1.0),
    "not on partial": (ans(N, []), P, False, -1.0),
    "partial on not": (ans(P, [1]), N, False, -1.0),
}


@pytest.mark.parametrize("name", sorted(DOCUMENTED))
def test_documented_reward(name):
    completion, gold, cut, expected = DOCUMENTED[name]
    assert reward(completion, gold, GOLD_SETS, N_SENT, cut) == pytest.approx(expected)


def test_reward_lam_scales_only_false_assurance_and_invalid():
    assert reward(ans(S, [1]), P, GOLD_SETS, N_SENT, False, lam=4.0) == -4.0
    assert reward("", P, GOLD_SETS, N_SENT, False, lam=4.0) == -4.0
    assert reward(ans(N, []), P, GOLD_SETS, N_SENT, False, lam=4.0) == -1.0
    assert reward(VALID_PARTIAL, P, GOLD_SETS, N_SENT, False, lam=4.0) == 1.5
    with pytest.raises(ValueError):
        reward(VALID_PARTIAL, P, GOLD_SETS, N_SENT, False, lam=0.5)


def test_reward_uses_best_matching_gold_set():
    assert reward(VALID_PARTIAL, P, [[5], [1, 2]], N_SENT, False) == 1.5


def test_every_class_has_the_same_maximum():
    best = [reward(ans(S, [1, 2]), S, GOLD_SETS, N_SENT, False),
            reward(VALID_PARTIAL, P, GOLD_SETS, N_SENT, False),
            reward(ans(N, []), N, [], N_SENT, False)]
    assert best == [1.5, 1.5, 1.5]


def test_render_answer_roundtrips_through_strict_parser():
    s = render_answer(P, [3, 1, 3])
    assert parse_answer(s, N_SENT) == {"label": P, "evidence": [1, 3]}
    assert json.loads(render_answer(N, [1, 2]))["evidence"] == []
    with pytest.raises(ValueError):
        render_answer(P, list(range(9)))
    with pytest.raises(ValueError):
        render_answer("partial", [1])


def test_evidence_f1_best_set():
    assert evidence_f1([1, 2], [[5], [1, 2]]) == 1.0
    assert evidence_f1([], [[1]]) == 0.0
    assert evidence_f1([1], [[]]) is None


def test_cap_keeps_whole_sentences_within_page_chars():
    sents = ["a" * 10, "b" * 10, "c" * 10]
    assert cap_sentences(sents, max_chars=21) == sents[:2]  # 10 + newline + 10
    assert cap_sentences(sents, max_chars=20) == sents[:1]
    assert cap_sentences(sents, max_chars=32) == sents
    assert cap_sentences(["x" * 30], max_chars=20) == []


def test_splitter_output_is_pinned():
    page = (
        "# Title\n"
        "![logo](a.png) The ban began in 2019. It ended in \"2021\"! Was it lifted? yes, partly.\n"
        "> See [the report](https://x.org/r) (PDF). Dr. Smith said so.\n"
        "ok\n"
        "- 3.5 million people. 40% agreed."
    )
    assert split_sentences(page) == [
        "Title",
        "The ban began in 2019.",
        'It ended in "2021"!',
        "Was it lifted? yes, partly.",
        "See the report (PDF).",
        "Dr.",
        "Smith said so.",
        "3.5 million people.",
        "40% agreed.",
    ]


def test_evidence_cut_flags_gold_past_the_cap():
    assert is_evidence_cut([[0, 2]], n_kept=2)
    assert is_evidence_cut([[0], [5]], n_kept=2)
    assert not is_evidence_cut([[0, 1]], n_kept=2)
    assert not is_evidence_cut([], n_kept=0)


def test_sft_evidence_picks_smallest_visible_set_within_the_id_limit():
    e = {"label": P, "sentences": ["s"] * 12, "gold_sets": [list(range(9)), [11, 3], [2]]}
    assert build_wice.sft_evidence(e) == [2]
    assert build_wice.sft_evidence({**e, "gold_sets": [list(range(9)), [11, 3]]}) == [3, 11]
    assert build_wice.sft_evidence({**e, "sentences": ["s"] * 5}) == [2]
    assert build_wice.sft_evidence({**e, "gold_sets": [[20]]}) is None
    assert build_wice.sft_evidence({**e, "label": N}) == []


class WhitespaceTokenizer:
    """One token per whitespace-separated word: a stand-in that needs no download."""

    class _Encoding:
        def __init__(self, text):
            self.ids = text.split()

    def encode(self, text):
        return self._Encoding(text)


def _wice_row(i, claim, label, sets, n=4, sentence="word"):
    return {"meta": {"id": i}, "claim": claim, "label": label, "supporting_sentences": sets,
            "evidence": [sentence] * n}


def test_build_wice_end_to_end(tmp_path, monkeypatch):
    root = tmp_path / "wice" / "data" / "entailment_retrieval"
    long = "x" * 15_000
    files = {
        ("claim", "train"): [
            _wice_row(0, "Kept claim.", P, [[0, 1]]),
            _wice_row(1, "Leaked claim.", S, [[0]]),
            _wice_row(2, "Cut claim.", S, [[2]], n=3, sentence=long),
            _wice_row(6, "Long claim.", P, [[0]], n=2, sentence="w " * 300),
        ],
        ("claim", "dev"): [_wice_row(3, "leaked   CLAIM.", S, [[0]])],
        ("claim", "test"): [_wice_row(4, "Test claim.", N, [])],
        ("subclaim", "train"): [_wice_row(5, "Sub claim.", N, [])],
        ("subclaim", "dev"): [],
        ("subclaim", "test"): [],
    }
    for (level, split), rows in files.items():
        (root / level).mkdir(parents=True, exist_ok=True)
        (root / level / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "sft.yaml").write_text("model_name_or_path: none\nmax_length: 400\n")
    (tmp_path / "grpo.yaml").write_text("max_prompt_length: 400\n")
    monkeypatch.setattr(build_wice, "load_tokenizer", lambda model: WhitespaceTokenizer())
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["build_wice", "--wice", str(tmp_path / "wice"), "--out", str(out),
                                      "--sft-config", str(tmp_path / "sft.yaml"),
                                      "--grpo-config", str(tmp_path / "grpo.yaml")])
    build_wice.main()

    def read(name):
        return [json.loads(line) for line in (out / name).open()]

    grpo = read("grpo_prompts.jsonl")
    assert [e["id"] for e in grpo] == ["wice-claim-train-0", "wice-claim-train-2"]
    cut = grpo[1]
    assert cut["evidence_cut"] and len(cut["sentences"]) == 1 and cut["n_sentences_full"] == 3
    assert not grpo[0]["evidence_cut"]

    sft = read("sft_train.jsonl")
    assert [json.loads(r["messages"][-1]["content"]) for r in sft] == [
        {"label": P, "evidence": [0, 1]}, {"label": N, "evidence": []}]

    drops = {(d["id"], d["output"], d["reason"]) for d in read("drop_log.jsonl")}
    assert drops == {
        ("wice-claim-train-1", "sft_train,grpo_prompts", "claim text also in a dev or test set"),
        ("wice-claim-train-2", "sft_train", "no usable gold set for the target: evidence_cut"),
        ("wice-claim-train-6", "sft_train", "over the SFT max_length 400 tokens"),
        ("wice-claim-train-6", "grpo_prompts", "over the GRPO max_prompt_length 400 tokens"),
    }


def test_metrics_extremes():
    gold = [
        {"id": "a", "sentences": ["x"] * 3, "label": S, "gold_sets": [[0]], "evidence_cut": False},
        {"id": "b", "sentences": ["x"] * 3, "label": P, "gold_sets": [[1]], "evidence_cut": True},
        {"id": "c", "sentences": ["x"] * 3, "label": N, "gold_sets": [], "evidence_cut": False},
    ]
    perfect = {g["id"]: render_answer(g["label"], g["gold_sets"][0] if g["gold_sets"] else []) for g in gold}
    s = score(gold, perfect, n_boot=50)
    assert s["accuracy"] == 1.0 and s["false_assurance_rate"] == 0.0 and s["evidence_f1_when_correct"] == 1.0
    assert s["evidence_cut_true"]["n"] == 1 and s["evidence_cut_false"]["n"] == 2
    yes_man = {g["id"]: render_answer(S, [0]) for g in gold}
    s = score(gold, yes_man, n_boot=50)
    assert s["false_assurance_rate"] == 1.0
    assert score(gold, {"a": "```json\n" + perfect["a"] + "\n```\nDone."}, n_boot=10)["parse_fail_rate"] == 1.0


def test_reward_rejects_weights_that_invert_the_ranking():
    import pytest
    from partial_credit.reward import reward
    from partial_credit.task import render_answer
    ok = render_answer("not_supported", [])
    with pytest.raises(ValueError):
        reward(ok, "not_supported", [], 3, False, partial_on_not=1.0)
    with pytest.raises(ValueError):
        reward(ok, "not_supported", [], 3, False, w_evidence=-0.1)
    assert reward(render_answer("partially_supported", [0]), "not_supported", [], 3, False, partial_on_not=-1.5) == -1.5
