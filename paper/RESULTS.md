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
