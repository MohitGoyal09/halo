# Paper-stage experiments: pre-registration (written 2026-12-12, before any result below exists)

Branch `paper` of halo-private, worktree ~/research/halo-paper. Not part of the submission. A result moves into the
submission (branch partial-credit) only if it passes its rule here and is ready before Dec 14, 1:29 PM IST; it never
changes the submitted system (E7-S, k=5) or its judged numbers.

Already measured (descriptive, saved predictions, no new test look of a new system): the k dial on test
(k=4..7: FA 45/33/21/14 of 247, recall 97/86/76/66 of 111, macro-F1 0.751/0.748/0.745/0.730), the paired
accuracy test vs Claude Opus 5.5 (37 vs 42 discordant, exact p = 0.65), and vote agreement vs truth.

## P2. Transfer to Community Notes (50 items, our False Assurance gold: 24 supports / 13 partial / 13 silent)
- Run: the 7 E7 members (vLLM, greedy) on eval_fa_gold and its claim-only ablation; vote k=5 as submitted.
- Primary view (review fix C3): 2-class, supported vs not fully supported. Report FA (of 26) and supported recall
  (of 24) with Wilson intervals, against the base model and the existing frontier numbers on the same 50.
- Claim: descriptive only ("not detectably worse than base" or not). n = 50 cannot rank models. Claude Opus is not
  an independent baseline here (it wrote the claims and was picked as judge on these labels).
- Reads the page: claim-only FA and recall must differ from full input; otherwise report memorization risk.

## P3. Evidence from the vote
- Rule fixed now: the vote's evidence = the evidence of the earliest member (E7 order) whose label equals the voted
  label. Score evidence F1 on claim test rows with gold sets and no evidence cut, for correct supported/partial
  answers, against the single best member and against Claude Opus 5.5 with the same scorer.
- Descriptive; does not change any label metric.

## P4. Second model family: Llama-3.2-3B-Instruct
- Same plain SFT recipe as SFT-v2 (configs/sft.yaml, sft_train.jsonl, 2 epochs, seed 0, LoRA r=64), base swapped.
- Checkpoint chosen on claim dev by macro-F1 (as for every member). Base Llama scored on dev with the same prompt.
- Hypothesis: the recipe is not Qwen-specific. Prediction if true: dev macro-F1 gain over its own base of at least
  +0.15 (Qwen got +0.18: 0.521 -> 0.704). Fails if the gain is below +0.10.
- If it passes: ONE claim-test run of the chosen checkpoint, reported as a generality result, not as a member.

## P5. Seed variance (only if budget remains after P2-P4)
- Two more training seeds (1, 2) of the plain SFT member (SFT-v2 recipe). Report dev and test spread of the single
  member; no selection among seeds.

## P6. Blind human audit (needs Mohit and Ananya; prepared, not run by Claude)
- 100 claim-test items: all E7-S errors at the supported/partial boundary plus a random sample of correct ones,
  shuffled, labels and model answers hidden. Two labellers, kappa reported. Measures how many "errors" are label noise.

Budget: about 130 USD of Modal left on 2026-12-12; stop new GPU work at 40 USD left.

## Addendum (2026-12-12, after the two reviews, before any P7/P8 number is computed)

### P7. Diversity or just more models?
- S3 = plain majority vote of 3 SFT-v2 seeds (seed 0 ck140, seed 1 ck120, seed 2 ck120): one recipe, three seeds.
- D3 = plain majority vote of 3 different SFT recipes, all Qwen3-4B, 2 epochs, seed 0: SFT-v2 (plain answers), C6
  (fact-by-fact targets), C9 (contested training claims dropped). Fixed now; no GRPO, no 8B, so only the training
  view differs. Ties go to SFT-v2 in both.
- Also the strict versions (supported needs 3 of 3).
- All predictions from the vLLM harness (greedy); dev from the checkpoint-selection runs, test from one run each.
- Hypothesis: diversity of training view, not the number of models, gives the ensemble gain. Prediction if true: D3
  dev macro-F1 at least 0.02 above S3. Report dev and test for both, with a paired bootstrap of D3 - S3 on test. No
  choice is made from the test numbers.

### P8. Cost and calibration (no new runs)
- Cost per claim on claim test: E7-S (Modal H100 billing of the end-to-end eval run), single members, Claude Opus 5.5
  and Claude Haiku 5.5 (logged tokens x list price), Gemini (logged tokens; price not given if not published to us).
- Selective prediction: accuracy vs coverage when abstaining on claims where fewer than m of 7 members agree on the
  label (m = 7..4). Calibration of the vote: AUROC of member agreement for correctness, and ECE with agreement/7 as
  confidence (10 bins).
