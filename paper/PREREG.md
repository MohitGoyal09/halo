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

## Addendum 2 (2026-12-12, before any number below is computed): paper round

### P9. More families in the vote (the P7 finding says views, not seeds, give the gain)
- New members: Llama-3.2-3B SFT (already trained, ck140) and Phi-4-mini-instruct SFT (same plain recipe, 2 epochs,
  seed 0, checkpoint chosen on dev). E8 = E7 + Llama; E9 = E7 + Llama + Phi. Strict vote with k chosen on dev by the
  E7-S rule: highest dev macro-F1 among k with dev FA <= 0.120.
- Replaces E7-S in the paper only if dev macro-F1 >= 0.750 (E7-S dev 0.740 + 0.010). Then ONE test run.
  Otherwise reported as dev-only. Dev numbers use adapter/merged vLLM answers for every member.

### P10. Fairer frontier baselines: few-shot
- Same system prompt plus 3 fixed training examples (one per label, chosen by a fixed rule: the shortest training
  claim of each label whose gold evidence fits; pages shown as the gold sentences plus their two neighbours).
- Claude Haiku 5.5 and Gemini Pro on dev and test; Claude Opus 5.5 on test only (cost). Reported next to zero-shot.

### P11. Larger open model, zero-shot
- Qwen3-30B-A3B-Instruct-2507 (same family and release as our base, about 7x the parameters, no thinking mode; no
  fine-tuning, same prompt, greedy) on dev and test: is size alone enough? (Changed from Qwen3-32B before running:
  its default thinking mode does not fit the 256-token answer budget.)

### P12. Second benchmark: SciCiteVal (CC BY 4.0; 1,034 scientific citation contexts with the cited evidence passage;
labels Correct / Incorrect / Unrelated)
- Mapping fixed now: Correct -> supported; Incorrect and Unrelated -> not fully supported (2-class view, the primary
  view as for Community Notes). Claim = citation context, sentences = the evidence passage split into sentences.
- Systems: E7-S (vLLM members), base Qwen3-4B, Claude Haiku 5.5, Gemini Pro. Zero-shot transfer, no tuning.
  Report FA and supported recall with Wilson intervals, and accuracy.

### P13. One model distilled from the diverse vote (cross-fitted)
- WiCE train is split into 2 folds by Wikipedia article (hash of the article title). For each of the 3 D3 views
  (SFT-v2 plain, C6 fact-by-fact, C9 filtered), a member is trained on one fold and answers the claims of the other.
- Distilled data: the plain SFT data, with each training CLAIM row's target replaced by the cross-fitted D3 vote
  (plain majority, ties to the plain view; evidence from the earliest member giving that label); subclaim rows as is.
- Fold members use their last checkpoint (fixed before training, no dev look). One Qwen3-4B is then trained on the
  distilled data with the SFT-v2 recipe; its checkpoint is chosen on dev.
- Prediction if distillation works: dev macro-F1 >= 0.714 (SFT-v2 0.704 + 0.010). If it passes: ONE test run.

### P14. Twisted-claim training (targets the P12 weak point)
- From WiCE TRAIN claims labelled supported, gemini-3.8-flash rewrites each claim with exactly one changed fact
  (a reversed meaning, a swapped concept or entity, or a changed number) so the same page no longer supports it.
  Rows are added to the plain SFT-v2 data as not_supported with empty evidence (up to 450 rows; a rewrite is kept only
  if it differs from the original and is under 1.5x its length). Same recipe, seed 0; checkpoint chosen on WiCE dev.
- Prediction: on SciCiteVal's twisted citations (Opposite + Change Concept + Change Number, 243 items) the single
  model's false "supported" falls by at least 30% relative to SFT-v2 alone (61/243: 18 Opposite, 40 Change Concept, 3 Change Number), while WiCE dev macro-F1 stays at
  or above 0.694 (SFT-v2 0.704 - 0.010). Both must hold. SciCiteVal is an outside test set; one look.
- Disclosure: generated text enters training here (unlike every submitted member).
