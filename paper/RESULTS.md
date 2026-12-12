# Paper-stage results (rules in PREREG.md; filled as results arrive)

## Analysis on saved test answers (already in the submission writeup, 2026-12-12)
- Safety dial (k=4..7): FA 45/33/21/14 of 247, recall 97/86/76/66 of 111, macro-F1 0.751/0.748/0.745/0.730.
  Runs along the Claude Opus / Haiku trade-off line; Gemini Pro better at the strict end. results/dial_test.json.
- Paired accuracy vs Claude Opus 5.5: 37 vs 42 discordant of 358, exact McNemar p = 0.65.
- Vote agreement: 7/7 "supported" -> 66/80 truly supported; 0/7 -> 172/177 not; 101 claims (28%) in between.

## P3. Evidence from the vote (claim test, correct supported/partial answers, no cut)
Vote evidence F1 0.815; single members 0.800-0.836; Claude Opus 5.5 0.850; Gemini Pro 0.875.
results/paper/p3_evidence.json. Reading: the vote keeps member-level evidence quality; frontier models cite better.

## P2. Community Notes transfer (50 items, 2-class view; Wilson 95%)
| System | FA (of 26) | supported recall (of 24) | unparsed |
|---|---|---|---|
| E7-S, k=5 (submitted rule) | 1 [0.01, 0.19] | 14 [0.39, 0.76] | 0 |
| base Qwen3-4B | 1 | 15 | 3 |
| SFT-v2 alone | 3 | 15 | 0 |
| MiniCheck-7B | 1 | 16 | 0 |
| Claude Opus 5.5 (not independent: wrote the claims) | 0 | 14 | 2 |
| Claude Haiku 5.5 | 0 | 13 | 0 |
| Gemini Pro | 0 | 9 | 0 |
Claim-only (no page): E7-S, base and SFT-v2 all reach 0/24 recall, so answers come from reading the page.
Reading (as pre-registered): trained on Wikipedia citations, the vote is not detectably worse than the base or the
frontier models on real fact-check citations; n = 50 cannot rank them. Every system is near 0 false assurance here.
results/paper/p2_community_notes.json.

## P4. Llama-3.2-3B-Instruct, same recipe
- Base, claim dev, same prompt: macro-F1 0.168, accuracy 0.158, FA 0.064, unparsed 25.5%.
- SFT (2 epochs, seed 0, assistant marker set for the Llama template), checkpoint chosen on dev: ck140, dev macro-F1
  0.661 (ck80-160: 0.572, 0.595, 0.636, 0.661, 0.651). Gain over its base +0.49: passes the +0.15 rule (part of the
  gain is learning the answer format; the base leaves 25% unparsed).
- ONE claim-test look (vLLM harness, greedy): macro-F1 0.712 [0.654, 0.768], accuracy 0.740, FA 36/247 (0.146),
  supported recall 81/111, unparsed 0.6%. Base Llama on test: 0.128 (21% unparsed).
- Reads the page: claim-only 0.064, shuffled pages 0.055 (base: 0.101 and 0.055).
- Community Notes (3-class view from evaluate): FA 6/26, macro-F1 0.626; worse than the Qwen members there (2-class
  view for E7-S: 1/26).
- Reading: the recipe transfers to another family and a smaller model at the same test score as Qwen SFT-v2 (0.711
  judge harness, 0.715 vLLM). It does not by itself lower false assurance (same as Qwen's base, 0.146).

## P5. Seeds 1 and 2 of the SFT-v2 recipe (checkpoint per seed chosen on dev, as for members; vLLM harness)
| Seed | dev pick | dev macro-F1 | test macro-F1 | test FA | test recall |
|---|---|---|---|---|---|
| 0 (shipped SFT-v2) | ck140 | 0.704 | 0.715 | 45/247 | 85/111 |
| 1 | ck120 | 0.689 | 0.713 | 41/247 | 83/111 |
| 2 | ck120 | 0.706 | 0.727 | 52/247 | 91/111 |
Mean test macro-F1 0.718 (range 0.014). False assurance varies more (41-52 of 247): a single model's safety depends on
the seed; the vote's k sets it explicitly.

## P6. Blind audit
- Sheet ready (local only, page text is third-party): ~/research/partial-credit-handoff/audit_test/ (55 E7-S
  boundary errors + 45 correct, shuffled; labels.csv for Mohit and Ananya; key.json hidden).

## Not run, with reason
- Distilling the vote into one model on WiCE train: the members were trained on those claims, so their train-set
  votes are expected to copy the gold labels (not measured); a fair test needs cross-fitted members (k-fold retraining), about 5x the cost.

## P7. Diversity or just more models? (vLLM harness; plain majority, ties to SFT-v2)
| System | dev macro-F1 | test macro-F1 | test FA | test recall |
|---|---|---|---|---|
| S3: 3 seeds of SFT-v2 | 0.704 | 0.713 | 46/247 | 85/111 |
| D3: SFT-v2 + C6 + C9 (3 training views) | 0.723 | 0.747 | 41/247 | 90/111 |
| S3 strict (3/3 for supported) | 0.696 | 0.720 | 36/247 | 80/111 |
| D3 strict (3/3 for supported) | 0.719 | 0.735 | 25/247 | 73/111 |
Members alone: seeds 0.704/0.684/0.709 dev, 0.715/0.713/0.727 test; views 0.704/0.735/0.706 dev, 0.715/0.715/0.726 test.
- Pre-registered prediction (D3 at least +0.02 over S3 on dev): dev +0.019, missed by 0.001. Test D3 - S3 = +0.034,
  paired bootstrap 95% [+0.013, +0.057].
- Reading: voting seeds of one recipe adds nothing over its members; voting different training views adds about 0.02
  to 0.03 over the best member. The ensemble gain comes from diversity of view, not from the number of models.
  results/paper/p7_diversity.json.

## P8. Cost and calibration (claim test, saved answers)
- Selective prediction (abstain unless at least m of 7 members give the same label): m=7 coverage 65.1%, accuracy
  87.6%; m=6 75.7%, 84.9%; m=5 88.5%, 81.4%; m=4 99.2%, 78.6%; all claims 78.3%.
- Agreement as a confidence score: AUROC 0.69 for telling right from wrong answers; ECE 0.116 with agreement/7 as the
  probability (overconfident: unanimous answers are right 87.6% of the time).
- Cost per claim: E7-S about $0.0070 (35 min of one H100 at Modal's $0.001192/s, transformers at batch 4, after the
  download); one 4B member about $0.0007; Claude Opus 5.5 $0.0166 and Claude Haiku 5.5 $0.0005 (logged tokens at list
  price); Gemini Pro used about 2,459 prompt and 24 completion tokens per claim (price not computed).
  results/paper/p8_cost_calibration.json.

## P10. Few-shot frontier baselines (3 fixed training examples; same strict parser)
| System | dev macro-F1 | test macro-F1 | test FA | test recall | unparsed (test) |
|---|---|---|---|---|---|
| Claude Haiku 5.5, zero-shot -> few-shot | 0.744 -> 0.736 | 0.723 -> 0.717 | 17 -> 22 | 70 -> 69 | 0 -> 1.4% |
| Gemini Pro, zero-shot -> few-shot | 0.751 -> 0.760 | 0.725 -> 0.729 | 9 -> 15 | 63 -> 65 | 0 -> 0 |
| Claude Opus 5.5, zero-shot -> few-shot | 0.754 -> (not run) | 0.756 -> 0.763 | 24 -> 27 | 79 -> 84 | 0 -> 0 |
Paired against E7-S on test (ours minus theirs, 1,000 resamples): few-shot Opus -0.016 [-0.070, +0.042], McNemar 31 vs
39, p = 0.40; few-shot Gemini Pro +0.018 [-0.038, +0.070], p = 0.74; few-shot Haiku +0.031 [-0.018, +0.082], p = 0.28.
Reading: examples move the frontier models by under 0.01; the conclusion (statistically level) is unchanged.
results/paper/p10_fewshot_paired.json.

## P12. Second benchmark: SciCiteVal (1,034 scientific citations; 2-class: Correct vs Incorrect/Unrelated)
| System | FA (wrong citations called supported) | recall (correct ones found) | 2-class accuracy | unparsed |
|---|---|---|---|---|
| E7-S, k=5 | 67/732 (9.2%) | 175/302 (57.9%) | 0.812 | 1 |
| E7 plain majority | 85/732 (11.6%) | 199/302 (65.9%) | 0.818 | 1 |
| SFT-v2 alone | 82/732 (11.2%) | 176/302 (58.3%) | 0.799 | 2 |
| C8 alone | 71/732 (9.7%) | 192/302 (63.6%) | 0.825 | 55 |
| Claude Haiku 5.5 | 44/732 (6.0%) | 171/302 (56.6%) | 0.831 | 4 |
| Gemini Pro | 17/732 (2.3%) | 141/302 (46.7%) | 0.828 | 0 |
False "supported" by error type (E7-S / Haiku / Gemini Pro): Opposite 10/2/1 of 58; Change Concept 30/13/3 of 143;
Change Number 4/1/1 of 42; Add Unmentioned Information 1/2/0 of 20; Tortured Phrases 22/26/12 of 39; Unrelated 0/0/0 of 430.
Reading: trained only on Wikipedia, the vote transfers to scientific citations at about the frontier's accuracy, with
the same profile as on WiCE (more recall, more false assurance than the cautious models). Its weak point is a subtly
twisted citation (reversed meaning, swapped concept), which the frontier models catch far more often; unrelated
evidence is never accepted. Base Qwen3-4B (untrained, same prompt): FA 66/732 (9.0%), recall 160/302 (53.0%),
2-class accuracy 0.799, 23 unparsed. So outside Wikipedia the training gain is small: at the same false assurance the
vote finds 15 more correct citations (+0.013 accuracy). On WiCE the same training adds +0.30 macro-F1; most of that
gain is specific to the training domain or to the 3-way boundary. results/paper/p12_scicite.json.

## P11. Larger open model, zero-shot: Qwen3-30B-A3B-Instruct-2507 (vLLM, same prompt, no training)
- Claim dev macro-F1 0.463 (FA 0.500); claim test 0.484, accuracy 0.492, FA 0.494 (it calls about half of the partly or
  unsupported claims "supported"); unparsed 1.4%. Community Notes (3-class view): FA 0.27.
- Reading: about 7x the parameters of our base, without training, scores near the 4B base (0.447) and far below the
  trained 4B models (0.71-0.77). Training on the task, not size, closes the gap.

## P9. More families in the vote (dev only unless the 0.750 bar is met)
- E8 = E7 + Llama-3.2-3B SFT (ck140, dev 0.661). k by the E7-S rule (best dev macro-F1 with FA <= 0.120): k=6, dev
  macro-F1 0.733, FA 0.098 (k=4..8: 0.734/0.732/0.733/0.710/0.672). Below the bar (0.750) and below E7-S (0.740):
  fails; not run on test. A weaker member adds noise rather than a useful view.
- Phi-4-mini SFT (same recipe, assistant marker set): dev answers malformed with the adapter and with merged weights
  alike (30-37% unparsed: runaway evidence lists, code fences); best checkpoint dev macro-F1 0.419. The recipe did not
  transfer to Phi-4-mini as configured (Llama did). E9 was not formed. Negative result; cause not diagnosed.

## Label noise: two independent labellers (training claims, no new runs)
- Cross-fitted D3 vote (members never trained on the claim's article) vs WiCE: disagrees on 330 of 1,231 claims.
  gemini-pro-latest (zero-shot) vs WiCE: disagrees on 342.
- Both disagree on the same 166 claims, against 92 expected if the two were independent (1.8x); on 161 of those 166
  they choose the same other label. The dominant change is WiCE "supported" -> "partially supported".
- Reading: a consistent part of the WiCE labels is contested by two different systems in the same direction. Both
  are language models and may share a bias, so this is evidence for label noise, not proof; the blind human audit
  (P6) decides. results/paper/label_noise_two_labellers.json.

## P13. One model distilled from the cross-fitted diverse vote
- Cross-fitted D3 vote on the 1,230 train claims: agrees with WiCE on 905 (73.6%); 839 targets changed.
- Distilled Qwen3-4B (SFT-v2 recipe), dev macro-F1 by checkpoint (100-174): 0.670, 0.658, 0.690, 0.690, 0.684. Best
  0.690 < 0.714 bar and below SFT-v2 (0.704): FAILS; not run on test. Training one model on the vote's labels does not
  carry the vote's gain into one model; the gain lives in the disagreement between views, not in the labels.

## P14. Twisted-claim training (447 Gemini-Flash rewrites added as not_supported)
- WiCE dev macro-F1 by checkpoint (120-190): 0.666, 0.693, 0.6939, 0.685, 0.684. Best 0.6939 vs the 0.694 floor:
  misses by 0.0002, so P14 FAILS as pre-registered (both conditions had to hold).
- SciCiteVal (descriptive after the dev failure; adapter harness for both): false "supported" on twisted citations
  (Opposite + Change Concept + Change Number, 243) falls from 63 (SFT-v2) to 41 (-35%); all wrong citations 83 -> 64
  of 732; recall 172 -> 171 of 302. Against the pre-registered baseline count of 61 (merged harness), -33%.
- Reading: targeted near-miss training fixes the outside weak point it was built for, without losing recall, at a WiCE
  dev cost within noise; it narrowly fails the rule we set.
