# Partial Credit: handoff (2026-12-11, about 03:00 IST)

> Internal working notes, kept for the record and superseded. Numbers here are from the vLLM harness before rounds 2-3;
> the submitted results are in `competition/WRITEUP.md` and `competition/round3.md`. Partner track used: modal only.

Read this first in a new session. Plan and rules: `competition/plan-v2.md`. Every number below is in
`results/metrics.jsonl` (latest row per system x set). Nothing here is a projection unless marked.

## 1. What this is

Halo Competition entry, track `ft-hf`, partners `modal`, `firecrawl`, `openrouter`. Team lead @MohitGoyal09, member
@isthatananya (both acknowledgments in `competition/SUBMISSION.md`). Branch `partial-credit` of the private copy
`MohitGoyal09/halo-private`; public fork `MohitGoyal09/halo` exists, nothing pushed there yet.

Task: Qwen3-4B-Instruct-2507 (LoRA, SFT then offline GRPO) labels whether a source supports, partly supports, or
does not support a claim, with evidence sentence ids. The dangerous error (saying "supported" when the source is only
partial or silent) costs -2 in the GRPO reward.

**Cutoff: Dec 13, 11:59 PM PT = Dec 14, 1:29 PM IST.** Final code in the public fork before it; nothing pushed after.

## 2. State right now

- No Modal job is running. **Mohit asked: no new GPU run without his explicit go.**
- GRPO-v2 finished (rc 0), checkpoints 100-1040 at `halo-runs:/checkpoints/grpo-v2/`. Not scored yet.
- All code and results are committed on `partial-credit` and pushed to the private copy.

## 3. Results (claim dev = 349 items, used for every choice; claim test = 358 items, scored once per system)

| Model | Set | macro-F1 | Acc | False assurance | Supported recall | Reward |
|---|---|---|---|---|---|---|
| Lazy: always partial + 1 overlap sentence | test | 0.250 | 0.601 | 0.000 | 0.000 | **+0.376** |
| Base, best prompt | test (final) | 0.451 | 0.461 | 0.138 (34/247) | 0.450 | -0.007 |
| Base, best prompt | dev | 0.521 | 0.521 | 0.120 | 0.461 | +0.140 |
| SFT-v1 ck80 (1 epoch) | dev | 0.662 | 0.682 | 0.201 | 0.739 | +0.498 |
| GRPO-v1 ck1066 (on SFT-v1 ck80) | dev | 0.696 | 0.716 | 0.171 | 0.748 | +0.603 |
| **SFT-v2 ck140 (2 epochs), best so far** | dev | **0.704** | **0.725** | 0.162 | **0.765** | **+0.638** |
| GRPO-v2 (on SFT-v2 ck140) | dev | not scored | | | | |

Base, other final sets: Community Notes (50) acc 0.62, macro-F1 0.599, FA 1/26; claim-only and shuffled-page
ablations collapse to macro-F1 0.05 (the base reads the page); authority cue flips 2/10 (WiCE) and 3/10 (CN) to
"supported".

Threshold curve on P(supported), claim dev (`partial_credit/threshold.py`, no retraining):

| Model | FA ~0.11-0.13 | FA ~0.16-0.19 |
|---|---|---|
| SFT-v1 ck80 | recall 0.54, macro-F1 0.635 (t=0.70) | recall 0.62-0.72 |
| SFT-v2 ck140 | recall 0.60-0.67, macro-F1 0.67-0.68 (t=0.70-0.75) | recall 0.72-0.81, macro-F1 0.68-0.69 |

Findings so far:
1. SFT is the big gain (+18 macro-F1 on dev). A second epoch moved the whole FA/recall curve up.
2. GRPO-v1 improved every metric over its SFT base and sits above that base's threshold curve, but gate G5 (FA CI
   below SFT's FA) fails: FA CI [0.12, 0.22] vs 0.201. Report as "improved, not significant".
3. Early GRPO checkpoints got worse (FA 0.31 at step 400) before recovering: plot it.
4. Main remaining error: partial called "supported" (45/191 for SFT-v1 ck80). Long pages are harder: acc 0.82 under
   40 sentences, 0.64-0.67 above.
5. Greedy SFT/GRPO FA (~0.16) is above the base's (0.12 dev, 0.138 test), so gate G2 likely fails at greedy. The fair
   claim is at equal FA (threshold fixed on dev before the test run): recall ~0.60-0.67 vs base 0.46.

## 4. Decisions still open (Mohit)

1. **Go for GRPO-v2 dev scoring** (one job, about 10 min, about $1): `select` on ck600/800/1000/1040 plus
   `label_probs`, then place it on the SFT-v2 curve.
2. **Which model ships:** the model with the better dev curve (GRPO-v2 or SFT-v2 ck140), with a threshold fixed on
   dev at the base-level FA point, greedy numbers reported next to it. The eval command must then apply the
   threshold (label_probs + threshold.py), and the writeup must say the threshold was fixed on dev.
3. **Frontier baselines** (about $30 OpenRouter, no GPU): needs the Halo OpenRouter key in `.env`
   (`OPENROUTER_API_KEY=`). Proposed: gpt-5.6-terra, gemini-4-carbon, claude-opus-5.5 (WiCE only: Opus wrote the CN
   claims), deepseek-v4.1-flash. Plus MiniCheck-7B on Modal.
4. Optional, only if time: retrieve-then-check for long pages; Qwen3-8B as a paper scaling point; lambda sweep.

## 5. Next commands (in order, each needs Mohit's go)

```bash
cd ~/research/halo-private   # host venv: ~/research/venvs/partial-credit/bin/python
# a) GRPO-v2 on dev, then its curve
modal run modal_app.py::select --run grpo-v2 --steps 600,800,1000,1040 --base /mnt/halo/merged/sft-v2_checkpoint-140
modal run modal_app.py::merge --run grpo-v2/checkpoint-<best> --base /mnt/halo/merged/sft-v2_checkpoint-140
modal run modal_app.py::label_probs --base /mnt/halo/merged/grpo-v2_checkpoint-<best> --name grpo-v2
python -m partial_credit.threshold --gold data/eval_claim_dev.jsonl --probs results/probs_grpo-v2_claim_dev.jsonl
# b) the shipped model, once: final eval on test, CN gold and ablations
modal run modal_app.py::evaluate --system <shipped> --base /mnt/halo/merged/<shipped> --final
python -m partial_credit.gates --system <shipped> --sft sft-v2-ck140
python -m partial_credit.ablations --eval data/eval_claim_test_cue.jsonl --name claim_test \
    --flips results/preds_<shipped>_claim_test.jsonl results/preds_<shipped>_claim_test_cue.jsonl
# c) baselines (needs .env key), reader pilot, push merged model to HF (private until final)
python -m partial_credit.openrouter_baseline --model <id> --eval data/eval_claim_test.jsonl --out results/preds_<name>_claim_test.jsonl
modal run modal_app.py::push --merged <shipped> --repo MohitGoyal09/partial-credit-qwen3-4b
```

Then: writeup on an HF Space ("Platforms used", "Team lead: @MohitGoyal09"), dataset card, X post draft, fill
`submission.yaml` (run, result, finetune, partner, writeup, trajectories with secrets removed, `final_review: true`),
push to the public fork before the cutoff.

## 6. What was built (all in this branch)

| File | Purpose |
|---|---|
| `partial_credit/task.py` | format, strict parser, prompt (chosen by prompt search on dev, 2 rounds, 8 prompts) |
| `partial_credit/reward.py` | plan v2 reward; `w_evidence` for the no-evidence ablation |
| `partial_credit/metrics.py` | FA + supported recall + macro-F1 together; bootstrap (clustered by post for CN), Wilson, cost matrices, alt labeller, reward by class |
| `partial_credit/lazy_policies.py` | lazy floor (gate G1) |
| `partial_credit/ablations.py` | claim-only, shuffled page, authority cue; paired cue flips |
| `partial_credit/gates.py` | G1-G5 from metrics.jsonl |
| `partial_credit/threshold.py` | FA vs recall curve from label probabilities |
| `partial_credit/reader_pilot.py` | 7-arm reader pilot (needs OpenRouter key) |
| `partial_credit/openrouter_baseline.py` | frontier baselines; failed calls retried, never scored; provenance logged |
| `partial_credit/prompt_search.py` | autoresearch scorer (binary criteria on dev); log in `results/prompt_search.jsonl` |
| `modal_app.py` | sft, select, merge (fp32, on the trained base), sample, grpo, evaluate (dev default, `--final` once), label_probs, prompt_search, push (merged model) |
| `tests/test_core.py`, `tests/test_eval_tools.py` | 126 tests: `~/research/venvs/partial-credit/bin/python -m pytest -q tests/test_core.py tests/test_eval_tools.py` |

Data (`data/`, git-ignored, rebuild with `build_wice.py` and `build_fa_ood.py`): WiCE from
`~/research/data/wice` (annotations ODC-BY; text CC-BY-SA + Common Crawl terms). CN page texts are third-party:
never publish `data/fa_pages.jsonl` or `pages.jsonl`.

Modal Volume `halo-runs`: checkpoints `sft-smoke`, `sft-v1`, `sft-v2`, `grpo-v1`, `grpo-v2`; merged models
`sft-v1_checkpoint-80`, `sft-v2_checkpoint-140`.

## 7. Rules that bite

- Claim test and CN gold are scored once per system (`evaluate --final` refuses a second run). Choose on dev only.
- No text in code or data that addresses a reviewer, judge or model (Halo disqualifies it): the cue ablation uses an
  ordinary page-like sentence on purpose.
- No secrets in git (`.env` is ignored). Commits are authored by Mohit only.
- Ananya pushes to this branch too: `git pull --rebase` before pushing; do not launch duplicate GPU runs.

## 8. Update after the test runs and two independent reviews (2026-12-11, later)

Final test (WiCE claim test, 358, scored once, single seed, merged models):

| System | macro-F1 | Acc | FA | Supported recall |
|---|---|---|---|---|
| base | 0.451 [0.40, 0.50] | 0.461 | 0.138 (34/247) | 0.450 |
| shipped SFT-v2 ck140, greedy | 0.715 [0.65, 0.77] | 0.743 | 0.182 (45/247) | 0.766 |
| shipped, t=0.75 (forced-prefix scorer; exploratory) | 0.695 | 0.735 | 0.101 (25/247) | 0.577 |
| GRPO-v2 ck800 (scored after the ship choice; exploratory) | 0.730 | 0.768 | 0.150 (37/247) | 0.802 |
| MiniCheck-7B (binary; FA and recall only) | - | - | 0.154 (38/247) | 0.784 |
| majority class (always partial) | 0.250 | 0.601 | 0 | 0 |

Corrections (these replace anything above that disagrees):
- Dev numbers for the shipped model are the MERGED ones: macro-F1 0.695, acc 0.716, FA 0.171. The 0.704/0.162 row is
  the adapter served by vLLM (5 items differ). Dev numbers are selection-optimistic by about 0.02-0.04 macro-F1
  (8 prompts, 2 SFT recipes, ~20 checkpoints, the threshold).
- "Safer than base" is NOT supported: G2 fails at greedy (0.182 vs 0.138), and at t=0.75 the FA drop is not
  significant (paired exact McNemar p=0.14). Recall gain at t=0.75 is p=0.016 (strict parser).
- The threshold idea came after dev showed greedy FA above base: a post-hoc operating-point shift. The forced-prefix
  scorer ends the prefix with a closing quote and disagrees with greedy on 8% of test items (26/29 toward
  "supported"). Fix before reuse: score `{"label": "<L>` without the closing quote.
- "The boundary is the ceiling" is NOT supported: oracle evidence and oracle subclaims gave +12 items vs merged T0
  (paired p~0.2); T2 has a length leak (not_supported oracle pages are 5 random sentences).
- GRPO and the -2 penalty: no lambda=1 control; G5 failed on dev; GRPO-v2 test FA 37 vs 45 is p=0.04 uncorrected,
  not significant after multiplicity. Do not switch the shipped model (that would be selection on test).
- MiniCheck: "matches at greedy" only (paired p>0.29); its macro-F1/acc rows are meaningless (binary).
- Cue: base 0 flips (WiCE) and 2 flips (CN) of 10; shipped 0 and 0. n=10, not informative.
- Contamination is not excluded (ablations only show the page is used).

Safe headline: "SFT raised macro-F1 0.451 -> 0.715 and supported recall 45% -> 77% on WiCE claim test (single seed);
false assurance did not improve at greedy (18.2% vs 13.8%)."

Open before submission (Halo audit): a judge-runnable eval script with transformers (no vLLM, no Modal) and numbers
re-measured with it; public HF model + eval dataset with cards; partner tracks (firecrawl and openrouter unused:
use them or remove them); builds_on link (following-the-checker now private: use the DOI); writeup, X post,
trajectories, manifest fields; near-duplicate train/test check; push to the public fork before the cutoff.
