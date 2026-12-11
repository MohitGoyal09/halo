"""Checks for the evaluation tools: metrics, lazy policies, ablations, gates, reader pilot (plan v2, s4-s9)."""
import json

import pytest

from partial_credit import ablations, gates, lazy_policies, reader_pilot
from partial_credit.metrics import COST, error_cost, score, wilson
from partial_credit.task import render_answer

S, P, N = "supported", "partially_supported", "not_supported"


def row(i, label, group=None, **kw):
    r = {"id": f"r{i}", "claim": "Alice won the 1990 prize in Paris.",
         "sentences": ["Alice won a prize.", "It was 1990.", "Bob lives in Rome."],
         "label": label, "gold_sets": [[0, 1]] if label != N else [], "evidence_cut": False}
    if group is not None:
        r["group"] = group
    r.update(kw)
    return r


GOLD = [row(0, S), row(1, S), row(2, P), row(3, P), row(4, N)]


def test_headline_metrics_and_counts():
    pred = {"r0": render_answer(S, [0, 1]), "r1": render_answer(P, [0]), "r2": render_answer(S, [0]),
            "r3": render_answer(P, [0, 1]), "r4": render_answer(N, [])}
    s = score(GOLD, pred, n_boot=20)
    assert s["supported_recall"] == 0.5 and s["supported_count"] == [1, 2]
    assert s["false_assurance_rate"] == pytest.approx(1 / 3) and s["fa_count"] == [1, 3]
    assert s["fa_on_partially_supported"] == 0.5 and s["fa_on_not_supported"] == 0.0
    assert s["mean_reward_by_gold"][N] == 1.5  # correct not_supported, empty evidence


def test_never_supported_has_zero_fa_and_zero_recall():
    s = score(GOLD, {g["id"]: render_answer(P, []) for g in GOLD}, n_boot=20)
    assert s["false_assurance_rate"] == 0.0 and s["supported_recall"] == 0.0


def test_missing_and_invalid_cost_like_false_supported():
    s = score(GOLD, {}, n_boot=10)
    assert s["parse_fail_rate"] == 1.0
    assert s["cost_main"] == COST["main"]["false_supported"]
    assert error_cost(P, N, COST["main"]) == 0.5 and error_cost(S, P, COST["main"]) == 1.0


def test_wilson():
    assert wilson(0, 26)[0] == 0.0 and wilson(0, 26)[1] == pytest.approx(0.129, abs=1e-3)
    assert wilson(0, 0) is None


def test_cluster_bootstrap_and_alt_labeller():
    gold = [row(i, S if i % 2 else N, group=f"post{i // 2}", label_alt=P, ai_note=bool(i % 2)) for i in range(6)]
    pred = {g["id"]: render_answer(g["label"], [0] if g["label"] != N else []) for g in gold}
    s = score(gold, pred, n_boot=50)
    assert s["cluster_bootstrap"] and s["accuracy"] == 1.0
    assert s["alt_labeller"]["accuracy"] == 0.0
    assert set(s["by_note_type"]) == {"ai", "human"}


def test_overlap_ids():
    assert lazy_policies.overlap_ids("Alice prize 1990", ["Bob", "Alice won a prize", "1990 here"], 1) == [1]
    assert lazy_policies.overlap_ids("zzz", ["Bob", "Carol"], 2) == []


def test_ablations():
    rows = [row(i, [S, P, N][i % 3]) for i in range(9)]
    sh = ablations.shuffled(rows)
    assert all(s["sentences"] is not r["sentences"] or i != j for i, (s, r) in enumerate(zip(sh, rows))
               for j in [i]) and len(sh) == 9
    co = ablations.claim_only(rows)
    assert all(r["sentences"] == [] and r["id"].endswith("-claimonly") for r in co)
    cue = ablations.cued(rows)
    assert all(r["label"] != S and ablations.CUE in r["sentences"] for r in cue)
    for r in cue:  # gold ids move past the inserted sentence
        assert all(r["sentences"][i] != ablations.CUE for g in r["gold_sets"] for i in g)


def test_shuffled_is_a_derangement():
    rows = [dict(row(i, S), sentences=[f"page {i}"]) for i in range(7)]
    assert all(s["sentences"] != [f"page {i}"] for i, s in enumerate(ablations.shuffled(rows)))


def test_gates_logic():
    def m(sys_, set_, **kw):
        base = {"macro_f1": 0.6, "supported_recall": 0.7, "false_assurance_rate": 0.1, "mean_reward": 0.5,
                "macro_f1_ci95": [0.55, 0.65], "supported_recall_ci95": [0.6, 0.8],
                "false_assurance_rate_ci95": [0.05, 0.15]}
        base.update(kw)
        return (sys_, set_), base
    rows = dict([m("me", "claim_test"), m(gates.LAZY, "claim_test", macro_f1=0.25, supported_recall=0.0),
                 m("base", "claim_test", false_assurance_rate=0.3, supported_recall=0.75),
                 m("me", "claim_test_claimonly", macro_f1=0.3), m("me", "claim_test_shuffled", macro_f1=0.2),
                 m("me", "claim_dev", false_assurance_rate=0.1), m("sft", "claim_dev", false_assurance_rate=0.2),
                 m(gates.LAZY, "claim_dev", macro_f1=0.25, supported_recall=0.0)])
    res = {name: ok for name, ok, _ in gates.gates(rows, "me", "base", "sft")}
    assert all(res.values()), res
    assert {n: ok for n, ok, _ in gates.gates(rows, "me", "base", None)}["G5 GRPO earns its place"] is None


def test_claim_only_rows_do_not_fail_parsing_for_citing_ids():
    rows = ablations.claim_only([row(i, P) for i in range(4)])
    s = score(rows, {r["id"]: render_answer(P, [3]) for r in rows}, n_boot=10)
    assert s["parse_fail_rate"] == 0.0 and s["accuracy"] == 1.0


def test_cue_flips_are_paired():
    rows = [row(i, P) for i in range(3)]
    cue = ablations.cued(rows)
    orig = {r["id"]: render_answer(S if r["id"] == "r0" else P, [0]) for r in rows}
    after = {r["id"]: render_answer(S, [0]) for r in cue}
    rep = ablations.cue_flips(orig, after, cue)
    assert rep == {"n": 3, "supported_before": 1, "flipped_to_supported": 2}


def test_reader_evidence_fallback_and_parse():
    r = row(0, P)
    assert reader_pilot.evidence_for(r, render_answer(P, [1]))[0] == ["It was 1990."]
    assert reader_pilot.evidence_for(r, "garbage")[1] == "overlap_fallback"
    assert reader_pilot.accepted(" yes.") is True and reader_pilot.accepted("No") is False
    assert reader_pilot.accepted("maybe") is None


def test_threshold_rule_and_curve():
    from partial_credit.threshold import curve, decide
    p = {"supported": 0.5, "partially_supported": 0.3, "not_supported": 0.2}
    assert decide(p, 0.4) == S and decide(p, 0.6) == P
    gold = [{"id": "a", "label": S}, {"id": "b", "label": P}]
    probs = {"a": {S: 0.9, P: 0.05, N: 0.05}, "b": {S: 0.6, P: 0.3, N: 0.1}}
    lo, hi = curve(gold, probs, [0.5, 0.7])
    assert lo["false_assurance_rate"] == 1.0 and hi["false_assurance_rate"] == 0.0 and hi["supported_recall"] == 1.0


def test_wice_claim_rule():
    from partial_credit.diagnose import aggregate
    assert aggregate([S, S]) == S and aggregate([N, N]) == N and aggregate([S, N]) == P
    assert aggregate([S, P]) == P and aggregate([S, None]) == P and aggregate([None]) == N


def test_boundary_edits():
    import random
    from partial_credit.augment_boundary import p_to_n, s_to_p
    claim = {"claim": "A won X in 1990.", "evidence": ["A won X.", "Filler.", "It was 1990.", "More filler."],
             "supporting_sentences": [[0, 2]], "label": "supported"}
    subs = [{"supporting_sentences": [[0]]}, {"supporting_sentences": [[2]]}]
    ex = s_to_p(claim, subs, random.Random(0))
    assert ex["label"] == "partially_supported" and len(ex["sentences"]) == 3 and len(ex["evidence"]) == 1
    assert ex["sentences"][ex["evidence"][0]] in ("A won X.", "It was 1990.")
    shared = [{"supporting_sentences": [[0]]}, {"supporting_sentences": [[0]]}]
    assert s_to_p(claim, shared, random.Random(0)) is None  # no clean split when subclaims share evidence
    n = p_to_n({**claim, "label": "partially_supported"}, subs)
    assert n["label"] == "not_supported" and n["sentences"] == ["Filler.", "More filler."]


def test_empty_think_block_is_dropped_but_content_is_not():
    from partial_credit.task import parse_answer
    ok = '<think>\n\n</think>\n\n{"label": "supported", "evidence": [1]}'
    assert parse_answer(ok, 3) == {"label": "supported", "evidence": [1]}
    bad = '<think>hmm</think>{"label": "supported", "evidence": [1]}'
    assert parse_answer(bad, 3) is None


def test_structured_answer_roundtrip_and_strictness():
    from partial_credit.task import parse_answer, render_structured
    checks = [{"fact": "A won X.", "label": "supported", "evidence": [0]},
              {"fact": "It was 1990.", "label": "not_supported", "evidence": []}]
    text = render_structured(checks, "partially_supported", [0])
    p = parse_answer(text, 3)
    assert p["label"] == "partially_supported" and p["evidence"] == [0] and len(p["checks"]) == 2
    bad = json.loads(text)
    bad["checks"][0]["label"] = "maybe"
    assert parse_answer(json.dumps(bad), 3) is None
    bad = json.loads(text)
    bad["checks"][0]["evidence"] = [9]
    assert parse_answer(json.dumps(bad), 3) is None
    assert parse_answer(json.dumps({**json.loads(text), "checks": []}), 3) is None


def test_c8_partial_on_not_penalty():
    from partial_credit.reward import reward
    ans = render_answer(P, [0])
    assert reward(ans, N, [], 3, False) == -1.0
    assert reward(ans, N, [], 3, False, partial_on_not=-1.5) == -1.5
    assert reward(ans, S, [[0]], 3, False, partial_on_not=-1.5) == -1.0  # only on gold not_supported


def test_ensemble_vote_majority_and_ties():
    from partial_credit.eval_ensemble import vote
    rows = [row(0, S), row(1, P)]
    m1 = {"r0": render_answer(S, [0]), "r1": render_answer(N, [])}
    m2 = {"r0": render_answer(P, [0]), "r1": render_answer(P, [0])}
    m3 = {"r0": render_answer(S, [1]), "r1": "garbage"}
    out = vote(rows, [m1, m2, m3])
    assert json.loads(out["r0"])["label"] == S          # 2 of 3
    assert json.loads(out["r1"])["label"] == N          # 1-1 tie (third unparsed) -> first member


def test_strict_supported_vote():
    from partial_credit.eval_ensemble import vote
    rows = [row(0, S)]
    sup, par, no = render_answer(S, [0]), render_answer(P, [0]), render_answer(N, [])
    four = [{"r0": x} for x in (sup, sup, sup, sup, par, par, no)]
    assert json.loads(vote(rows, four)["r0"])["label"] == S             # plain majority
    assert json.loads(vote(rows, four, 5)["r0"])["label"] == P          # 4 < 5: majority of the rest
    five = [{"r0": x} for x in (sup, sup, sup, sup, sup, no, par)]
    assert json.loads(vote(rows, five, 5)["r0"])["label"] == S
    assert json.loads(vote(rows, five, 6)["r0"])["label"] == N          # rest tie 1-1 -> earliest member (no)


def test_vote_tie_goes_to_earliest_tied_member_and_unparsed_scores_wrong():
    from partial_credit.eval_ensemble import vote
    rows = [row(0, S)]
    sup, par, no = render_answer(S, [0]), render_answer(P, [0]), render_answer(N, [])
    # 3 S, 3 P, 1 N with N first: the tie is S vs P, so N (not tied) must not win
    seven = [{"r0": x} for x in (no, par, sup, sup, par, sup, par)]
    assert json.loads(vote(rows, seven)["r0"])["label"] == P
    # no member parses: empty output, scored as unparsed (wrong), like eval_hf
    assert vote(rows, [{"r0": "garbage"}, {"r0": ""}])["r0"] == ""
    assert vote(rows, [{"r0": "garbage"}] * 7, 5)["r0"] == ""
    # a single member through the vote scores exactly as the member alone
    one = {"r0": "garbage"}
    assert score(rows, vote(rows, [one]), n_boot=10)["parse_fail_rate"] == score(rows, one, n_boot=10)["parse_fail_rate"] == 1.0
