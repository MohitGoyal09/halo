# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal
- Team lead: @MohitGoyal09
- Branch of the public fork that holds the final code: partial-credit

## What changed and why

We post-trained Qwen3-4B-Instruct-2507 with Halo's SFT (LoRA r=64, 2 epochs, `configs/sft.yaml`) to say whether a
web page supports, partly supports or does not support a claim, and to cite the evidence sentences
(`partial_credit/`). A cited source that supports only part of a claim is easy to mistake for full support; the
3-way label makes that case explicit. Training data is WiCE train (claim and subclaim levels, 4,634 rows); the
prompt was chosen on WiCE dev, and every checkpoint choice was made on dev. Offline GRPO with a -2 penalty on a
false "supported" was explored and not shipped, because it failed its pre-set gate on dev.

## Result

macro-F1 on the WiCE claim test (358 claims): 0.447 (base) -> 0.716 (ours, mean of 3 repeats: 0.711, 0.718, 0.718). One H100, transformers in the Halo
1.3.1 training image, bf16, greedy decoding, max 96 new tokens, batch 4, pages cut at 20,000 characters, seed 0,
3 repeats (batched GPU decoding is not bit-exact: one of 358 answers changed between our repeats; the base was
identical). Single training seed.

- false assurance rate (saying "supported" when the page is partial or silent), lower is better: 0.146 -> 0.182
  (worse)
- supported recall: 0.459 -> 0.766
- accuracy: 0.455 -> 0.742

## How to reproduce

```bash
python -m partial_credit.eval_hf --model Rockerleo/partial-credit-qwen3-4b --out /tmp/pc_eval
python -m partial_credit.eval_hf --model Qwen/Qwen3-4B-Instruct-2507 --out /tmp/pc_eval   # base
```

One GPU (measured on H100), about 5 minutes per model. Data: the public dataset
`Rockerleo/partial-credit-wice-eval`. Training: `modal run modal_app.py::sft --run sft-v2 --epochs 2`, then
`checkpoint-140` merged with `modal_app.py::merge`.

## What it builds on

- Halo (White Circle), https://github.com/whitecircle/halo
- Qwen3-4B-Instruct-2507 (Qwen team), https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507
- WiCE (Kamoi et al., EMNLP 2023, arXiv:2303.01432), https://github.com/ryokamoi/wice
- False Assurance / Following the Checker (Goyal and Bhattacharya, 2026), doi:10.5281/zenodo.24272376
  (supplementary 50-item eval only)
- Bespoke-MiniCheck-7B (Bespoke Labs, CC BY-NC 4.0), baseline only

## Limits

Single training seed. False assurance is not lower than the base model at greedy decoding. WiCE labels are noisy,
and Qwen3 may have seen Wikipedia and WiCE. Pages longer than 20,000 characters are cut. No frontier-model
baselines were run.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @isthatananya, 2026-12-10
- Rules read and accepted by: @MohitGoyal09, 2026-12-11
