# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507 (six of seven members; one member is Qwen/Qwen3-8B)
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal, firecrawl, lovable
- Team lead: @MohitGoyal09
- Branch of the public fork that holds the final code: partial-credit

## What changed and why

We post-trained Qwen3 models with Halo to say whether a web page supports, partly supports or does not support a
claim, and to cite the evidence sentences (`partial_credit/`). Seven members differ in what they learn from: plain
answers, fact-by-fact checks built from WiCE subclaims, training claims filtered with a stricter labeler, offline
GRPO with a cost on false "supported", and a larger base. The submitted system, E7-S, is their vote: "supported"
needs at least 5 of 7 members, otherwise the majority of the other labels. No checkpoint, member or vote threshold was
chosen on test, with rules written before each step; the strict vote was added after the plain vote's test result
(`competition/round2.md`, `competition/round3.md`).

## Result

macro-F1 on the WiCE claim test (358 claims): 0.447 (base Qwen3-4B) -> 0.749 (E7-S, mean of 3 runs: 0.748, 0.748,
0.751; runs 1-2 applied the k=5 vote to saved member answers, run 3 ran the final command end to end). One H100, transformers in the Halo 1.3.1 training image, bf16, greedy decoding, batch 4, pages cut at
20,000 characters, seed 0, 3 repeats. Single training seed per member.

- false assurance rate (lower is better): 0.146 -> 0.132
- supported recall: 0.459 -> 0.772
- accuracy: 0.455 -> 0.783

References on the same test and prompt: Claude Opus 5.5 0.756, Gemini Pro 0.725, Claude Haiku 5.5 0.723, Gemini
Flash 0.693. Paired tests put us level with Opus, Gemini Pro and Haiku on macro-F1 and accuracy, not ahead; Opus has lower false
assurance (0.097).

## How to reproduce

```bash
python -m partial_credit.eval_ensemble --out /tmp/pc_eval        # ours: the 7 public members, vote k=5
python -m partial_credit.eval_ensemble --members Qwen/Qwen3-4B-Instruct-2507 --supported-votes 0 --out /tmp/pc_eval   # base
```

One GPU (measured on H100), about 35 minutes for the ensemble after the weights are downloaded (a cold run fetches
about 65 GB: six 8 GB members and one 16 GB member, loaded one at a time). `--seed` changes only the bootstrap
intervals; decoding is greedy. The vote outputs a label only; evidence ids come from each member's answer. Data: the public dataset
`Rockerleo/partial-credit-wice-eval`. Training: the commands in `finetune.command`, run through `modal_app.py`.

## What it builds on

- Halo (White Circle), https://github.com/whitecircle/halo
- Qwen3-4B-Instruct-2507 and Qwen3-8B (Qwen team)
- WiCE (Kamoi et al., EMNLP 2023, arXiv:2303.01432), https://github.com/ryokamoi/wice
- False Assurance / Following the Checker (Goyal and Bhattacharya, 2026), doi:10.5281/zenodo.24272376
  (supplementary 50-item eval only)
- Bespoke-MiniCheck-7B (Bespoke Labs, CC BY-NC 4.0), baseline only
- gemini-pro-latest (Google), used only to choose which training claims two members drop

## Limits

Single training seed per member. The eval runs 7 models (about 35 minutes on one H100). False assurance is below the
base but not significantly, and above Claude Opus 5.5 (0.097). WiCE labels are noisy, and Qwen3 may have seen
Wikipedia and WiCE. Pages longer than 20,000 characters are cut. Dev was reused for many choices.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @isthatananya, 2026-12-10
- Rules read and accepted by: @MohitGoyal09, 2026-12-11
