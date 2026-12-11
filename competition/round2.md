# Round 2: can we raise the score? (written 2026-12-11, before any round-2 run)

Current shipped model: SFT-v2 ck140 (Qwen3-4B, 2 epochs). Merged, on WiCE claim dev (349): macro-F1 0.695,
FA 0.171, supported recall ~0.77. Judge-runnable test: macro-F1 0.716, FA 0.182.

What we know: 98% of errors are between neighbouring labels (partial vs supported, partial vs not); gold evidence or
gold subclaims add only ~3 dev points (not significant); SFT 1 -> 2 epochs moved the whole curve up; GRPO on top of
SFT-v2 was directionally better on test but within noise on dev.

## Candidates (each a hypothesis about what limits the score)

| Id | Change | Hypothesis | Prediction if true | Cost |
|---|---|---|---|---|
| C1 | Qwen3-8B, same SFT recipe (2 epochs) | capacity limits the boundary judgment | dev macro-F1 +0.03 or more | ~$6 |
| C2 | Qwen3-4B, 3 epochs | the 4B model is under-trained (1 -> 2 epochs helped) | dev macro-F1 +0.02, curve rises at the end | ~$3 |
| C3 | Self-consistency: 5 samples at T=0.7, majority label (ties -> greedy) on the shipped model | boundary calls are unstable, voting steadies them | dev macro-F1 +0.01 to +0.02 | ~$1 |
| C4 | Iterated offline GRPO: sample from GRPO-v2 ck800, train a second round | one offline round left signal unused | dev FA down at equal macro-F1 | ~$4 |

## Decision rule (fixed now)

1. Every candidate is scored on claim dev only, with the merged model where a merge applies, greedy unless the
   candidate is C3. Checkpoints within a run are chosen by dev macro-F1, as before.
2. A challenger replaces the shipped model only if its dev macro-F1 beats the shipped merged model (0.695) by at
   least 0.020 AND its dev FA is no more than 0.03 above 0.171. The margin covers checkpoint-selection optimism
   (about 0.02) and run-to-run noise.
3. If several pass, the one with the highest dev macro-F1 wins. Only the winner is run on test, once, with the
   judge-runnable script (3 repeats). The losers are reported as dev results.
4. If none passes, the shipped model stays and round 2 is reported as a negative result.
5. A model change (C1) changes `extra.model` in the manifest and the comparison base: the base for C1 is
   Qwen3-8B, scored with the same script.

## Addendum (2026-12-11, before C5 ran): C5 boundary examples

| C5 | Qwen3-4B, 2 epochs, SFT data + 909 boundary edits of WiCE train pages (276 supported -> partial by deleting one subclaim's evidence; 633 partial -> not supported by deleting all evidence) | the model lacks examples of near-miss support | dev macro-F1 +0.02, fewer partial -> supported errors | ~$3 |

Same decision rule. Built by `partial_credit/augment_boundary.py` from train only; rows over 8,192 tokens dropped.
