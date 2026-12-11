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

## Results (2026-12-11; dev, claim level, 349; best checkpoint by dev macro-F1; adapter served by vLLM)

Bar: dev macro-F1 >= 0.715 (shipped merged 0.695 + 0.020) and FA <= 0.201. The same recipe as shipped, adapter-served,
scores 0.704 / FA 0.162 (reference row).

| Id | Candidate | Best dev macro-F1 | FA | Recall | Verdict |
|---|---|---|---|---|---|
| ref | 4B, 2 epochs (shipped recipe) | 0.704 | 0.162 | 0.77 | - |
| C1 | Qwen3-8B, 2 epochs (ck174) | 0.701 | 0.179 | 0.79 | fail: capacity is not the limit at 8B |
| C2 | 4B, 3 epochs (ck200) | 0.686 | 0.171 | 0.78 | fail: overfits after 2 epochs (FA rises to 0.197) |
| C3 | vote of 5 samples, T=0.7 (merged) | 0.690 | 0.197 | 0.81 | fail: voting pushes toward "supported" |
| C4 | second offline GRPO round (ck200) | 0.699 | 0.141 | 0.74 | fail: trades recall for FA; parse failures rise to 3-7% later |
| C5 | + 909 boundary edits (ck206) | 0.669 | 0.158 | 0.73 | fail: partial->supported errors unchanged (37 vs 36); partial->not doubled (16 -> 36) |

Decision: no candidate passes; the shipped model stays (rule 4). Round 2 is a negative result: model size, more
epochs, voting, more GRPO and synthetic near-miss data did not move the supported/partial boundary on dev.
Note: C1 first scored 0/349 because Qwen3-8B's template opens every answer with an empty think block; the parser now
drops an empty think block (the 4B never emits one) and C1 was rescored from its saved predictions.

## Addendum (2026-12-11, before C6 ran): C6 fact-by-fact checking

| C6 | Qwen3-4B, 2 epochs, the same WiCE train rows (4,633) but the target first checks each fact (WiCE subclaim text, subclaim label, smallest visible evidence set), then gives the final label by WiCE's rule | the model judges the whole claim at once and misses the one fact that differs (e.g. "RAN" vs "Department of Defense") | dev macro-F1 +0.02 or more; fewer partial -> supported errors | ~$4 |

Same decision rule (dev macro-F1 >= 0.715, FA <= 0.201). Built by `partial_credit/build_structured.py`; prompt
`task.SYSTEM_STRUCTURED` (not searched; written once). Decoding up to 768 new tokens. The final label and evidence are
scored exactly as before; the checks are only validated for format.

### C6 result (2026-12-11)

| Checkpoint | dev macro-F1 | acc | FA | recall |
|---|---|---|---|---|
| ck140 (best) | 0.735 [0.684, 0.783] | 0.736 | 0.218 [0.168, 0.275] | 0.86 |
| ck176 (end) | 0.715 | 0.716 | 0.282 | 0.92 |

Verdict: fails rule 2 on false assurance (0.218 > 0.201), although it clears the macro-F1 bar (0.735 >= 0.715). It is
the first round-2 change that raises macro-F1 (+0.031 over the same recipe without checks). Error shift on dev:
supported -> partial falls 26 -> 14, partial -> supported rises 37 -> 49: checking facts one by one makes the model
call more facts "supported". The shipped model stays.

## Addendum (2026-12-11, before C7 ran): C7 = C6 + offline GRPO

| C7 | merged C6 ck140, then one round of offline GRPO (k=8 samples per training claim at T=1, plan-v2 reward with lambda=2, completions up to 768 tokens) | C6 is more accurate but too lenient; GRPO's measured effect is lower FA | dev macro-F1 >= 0.715 with FA <= 0.201 | ~$5 |

Same decision rule. The GRPO checkpoint is chosen by dev macro-F1 among those with FA <= 0.201; if none, C7 fails.

### C7 result (2026-12-11)

| Checkpoint | dev macro-F1 | acc | FA | recall | not_supported -> partial |
|---|---|---|---|---|---|
| ck400 | 0.704 | 0.713 | 0.248 | 0.85 | 12 |
| ck800 (best with FA <= 0.201) | 0.676 | 0.736 | 0.154 | 0.79 | 27 |
| ck1038 (end) | 0.674 | 0.734 | 0.150 | 0.79 | 27 |

Verdict: fails (best macro-F1 with FA <= 0.201 is 0.676 < 0.715). GRPO did cut C6's false assurance (0.218 -> 0.150)
at equal accuracy, but it did so by moving answers to "partially_supported": correct not_supported answers fell
from ~37 to ~14 of 43 (not -> partial 4 -> 27), which collapses the not_supported F1 and macro-F1. This is the lazy
"partial" drift the plan's lazy-policy analysis predicted: under the -2 penalty, "partial" is the answer that is
never punished hard. The shipped model stays. Round 2 is closed: 7 candidates, none passed.

## Addendum (2026-12-11, before C8 ran): C8 = C6 + offline GRPO with a balanced reward

| C8 | merged C6 ck140 + one offline GRPO round on the SAME C6 samples as C7, reward changed in one place: "partially_supported" on a gold not_supported claim costs -1.5 instead of -1 (false "supported" stays -2) | C7 drifted to "partial" because it was the answer never punished hard; a cost on lazy "partial" removes that safe harbor | dev macro-F1 >= 0.715 with FA <= 0.201 | ~$3 |

Same decision rule; checkpoint chosen by dev macro-F1 among those with FA <= 0.201.

### C8 result (2026-12-11)

| Checkpoint | dev macro-F1 | acc | FA | recall | not -> partial |
|---|---|---|---|---|---|
| ck1000 (best with FA <= 0.201) | 0.699 [0.636, 0.758] | 0.742 | 0.145 | 0.77 | 23 |
| ck1038 (end) | 0.694 | 0.736 | 0.145 | 0.76 | 23 |

Verdict: fails (0.699 < 0.715). The -1.5 cost on lazy "partial" helped against C7 (macro-F1 0.676 -> 0.699,
not -> partial 27 -> 23) and gives the highest dev accuracy and the lowest FA of any model so far (0.742, 0.145),
but not_supported is still under-predicted and macro-F1 stays below the bar. Shipped model stays.
