# Round 3: frontier ceiling and cleaner training labels (written 2026-12-11, before any round-3 call)

Gemini is reached through Google AI Studio's OpenAI-compatible API (`openrouter_baseline.py --provider gemini`), with
the exact task prompt, temperature 0. The API key lives in the git-ignored `.env`.

## R3a. Frontier baselines (no selection; reported as reference)

gemini-3.8-flash and gemini-pro-latest on WiCE claim dev (349) and claim test (358). Purpose: how high can a frontier
model agree with these labels? Not used to choose anything.

## R3b. Label cleaning of the TRAINING claims only

gemini-pro-latest labels all 1,231 WiCE claim-level training rows (the GRPO prompt set) with the task prompt, blind
to the gold label. A training claim is "contested" when Gemini's label differs from the WiCE label. Contested claim
rows are DROPPED from the SFT data (never relabelled); subclaim rows are kept. Dev and test gold labels are never
changed, so every score stays comparable.

| Id | Change | Hypothesis | Prediction |
|---|---|---|---|
| C9 | shipped recipe (4B, 2 epochs) on SFT data minus contested claim rows | inconsistent boundary labels in train blur the model's boundary | dev macro-F1 >= 0.715, FA <= 0.201 |
| C10 | C6 (fact-by-fact) recipe on the same cleaned data, minus contested claims' structured rows | cleaning also reduces C6's leniency | same bar |

Decision rule as in round 2 (dev macro-F1 >= 0.715 and dev FA <= 0.201; winner gets one judge-runnable test run).
Disclosure if a cleaned model ships: `finetune.generated_with` lists "Google AI Studio: gemini-pro-latest" (used to
filter training rows; no generated text enters the training data).

## Results (2026-12-11)

R3a, frontier baselines (exact task prompt, temperature 0):

| System | Set | macro-F1 | acc | FA | supported recall |
|---|---|---|---|---|---|
| gemini-3.8-flash | dev | 0.735 | 0.759 | 0.030 | 0.49 |
| gemini-3.8-flash | test | 0.693 [0.63, 0.75] | 0.749 | 0.024 | 0.41 |
| gemini-pro-latest | dev | 0.751 | 0.774 | 0.038 | 0.57 |
| gemini-pro-latest | test | 0.725 [0.67, 0.78] | 0.777 | 0.036 | 0.57 |
| ours, shipped (vLLM harness) | test | 0.715 [0.65, 0.77] | 0.743 | 0.182 | 0.77 |

A frontier model agrees with the WiCE test labels at about the same macro-F1 as our 4B model; Gemini sits at a
cautious operating point (FA ~3%, recall 41-57%), ours at a lenient one (FA 18%, recall 77%).

R3b, training-label cleaning: gemini-pro-latest contests 342 of 1,231 training claims, mostly WiCE "supported" it
calls "partial" (218). Dropping them:

| Id | Best dev checkpoint | macro-F1 | acc | FA | recall | Verdict |
|---|---|---|---|---|---|---|
| C9 | ck140 | 0.706 [-] | 0.736 | 0.132 | 0.72 | fail (macro-F1 < 0.715); same macro-F1 as the shipped recipe with 3 points less FA |
| C10 | ck160 | 0.709 [0.651, 0.762] | 0.716 | 0.222 | 0.81 | fail (macro-F1 < 0.715 and FA > 0.201); worse than C6 uncleaned (0.735) |

Decision: no candidate passes; the shipped model stays. Round 3 closed.

## Addendum (2026-12-11, before any test run of it): E7 ensemble

E7 = majority vote of the labels of all seven round-2/3 models with dev predictions (shipped SFT-v2 ck140, C6 ck140,
C8 ck1000, C9 ck140, C10 ck160, Qwen3-8B ck174, GRPO-v2 ck800); ties go to the best single dev model (C6). Rule
chosen as "all models", not searched: 60 subsets were looked at on dev first (best 0.740), so "all" is used to avoid
picking the luckiest subset. Dev (adapter-served members): macro-F1 0.738 [0.682, 0.788], acc 0.762, FA 0.150,
recall 0.81: passes the round-2 rule (>= 0.715, FA <= 0.201). Decision: E7 replaces the shipped model if its single
judge-runnable test run (merged members, transformers) is reported as is, whatever it shows; the test result does not
change the decision. Members are merged, made public, and the eval script runs every member and votes.

### E7 result (2026-12-11, the single pre-registered test run; judge-runnable script, merged members, transformers)

| System (WiCE claim test, 358) | macro-F1 | acc | FA | supported recall |
|---|---|---|---|---|
| base Qwen3-4B | 0.447 | 0.455 | 0.146 | 0.46 |
| shipped SFT-v2 (until now) | 0.711 (one run; mean of 3: 0.716) | 0.740 | 0.182 | 0.77 |
| gemini-pro-latest (reference) | 0.725 | 0.777 | 0.036 | 0.57 |
| **E7 vote of 7 members** | **0.756 [0.699, 0.805]** | **0.785** | 0.182 (45/247) | **0.88** |

Members on test, each alone: C8 0.765, C10 0.761, C9 0.726, GRPO-v2 0.726, C6 0.717, 8B 0.716, SFT-v2 0.711. C8 and C10
score above the vote on test, but both failed the dev rule (0.699, 0.709); switching to either now would be choosing
on test, so E7 ships as pre-registered. E7 does not lower false assurance (45/247, the same count as SFT-v2); its gain
is in macro-F1, accuracy and supported recall.

## Addendum (2026-12-11, before any number was computed for it): E7-S, a stricter vote for "supported"

E7-S(k): output "supported" only if at least k of the 7 members say "supported"; otherwise take the majority among
the members' non-"supported" labels (ties to the first member, C6). k = 4 is plain E7.
Choice of k (fixed now): among k in {5, 6, 7}, the one with the highest dev macro-F1 among those whose dev false
assurance is at most 0.120 (the base model's dev FA, so "safer than base" becomes the target); if none reaches 0.120,
the k with the lowest dev FA. Then ONE test computation of E7-S(k*) from the members' saved test predictions of the
E7 run. E7-S replaces E7 only if its dev macro-F1 is at least E7's dev macro-F1 minus 0.020 (0.718); otherwise E7
stays and E7-S is reported as an exploratory operating point.

### E7-S result (2026-12-11)

Dev: k=4 (E7) 0.738 / FA 0.150; k=5 0.740 / FA 0.115; k=6 0.725 / FA 0.090; k=7 0.687 / FA 0.064. Rule picks k*=5
(highest dev macro-F1 with dev FA <= 0.120); dev macro-F1 0.740 >= 0.718, so E7-S replaces E7.
Single test computation from the E7 run's saved member predictions: macro-F1 0.748 [0.688, 0.800], accuracy 0.782,
FA 0.134 (33/247) [0.093, 0.177], supported recall 0.775. Against E7 on test: FA 45 -> 33 false "supported", macro-F1
-0.008. Against the base model: FA 0.134 vs 0.146 (36/247), macro-F1 +0.30.

## Addendum (2026-12-11, before any E10 member was trained): E10-S

Dev leave-one-out on E7-S (macro-F1 change when a member is removed): C6 -0.033, SFT-v2 -0.021, C10 -0.015,
GRPO-v2 -0.014, C9 -0.005, C8 +0.001, 8B +0.001. Several distinct "views" (fact-check vs plain answers) carry the gain
(hypothesis H1: error diversity), so E10 adds three new views:
- C6s2: the C6 recipe (fact-check targets) with training seed 1.
- C10s2: the C10 recipe (fact-check targets, cleaned data) with training seed 1.
- C11: SFT (plain targets, 2 epochs) where the 1,231 training CLAIM rows carry gemini-pro-latest's label instead of
  WiCE's (evidence = the WiCE gold set when Gemini says supported/partial, empty when not supported); subclaim rows
  unchanged. A stricter labeler's view, predicted to lower false assurance.
E10-S = strict vote of the 10 members; k from {6, 7, 8}: highest dev macro-F1 among those with dev FA <= 0.115; if
none, lowest dev FA. E10-S replaces E7-S only if its dev macro-F1 >= 0.750 (E7-S dev 0.740 + 0.010); then ONE test
computation (new members decoded once on test with the judge-runnable script; the 7 old members' saved test
predictions reused). Otherwise E7-S stays and E10-S is reported as exploratory on dev only (no test look).

### E10-S result (2026-12-11, dev only)

New members (best dev checkpoint): C6s2 ck176 0.721 / FA 0.248; C10s2 ck162 0.725 / FA 0.218; C11 (Gemini-label
view) ck120 0.678 / FA 0.120. E10 on dev: majority 0.742 / FA 0.175; k=6 0.750 / FA 0.137; k=7 0.749 / FA 0.120;
k=8 0.744 / FA 0.094. Only k=8 meets FA <= 0.115, so k* = 8, dev macro-F1 0.744 < 0.750: E10-S does not replace E7-S
and is NOT run on test (no extra test look). E7-S stays the shipped system. E7 / E7-S test repeats from the saved
member predictions: E7 0.756, 0.756, 0.760; E7-S 0.748 (run 1; run 2 identical predictions), 0.751 (run 3);
FA 33, 33, 32 of 247.

### Claude baselines (2026-12-11; Anthropic SDK, exact task prompt, effort medium, no fallback; 0 refusals)

| System | Set | macro-F1 | acc | FA | supported recall |
|---|---|---|---|---|---|
| claude-haiku-5-5 | dev | 0.744 | 0.774 | 0.073 | 0.67 |
| claude-haiku-5-5 | test | 0.723 [0.657, 0.775] | 0.777 | 0.069 | 0.63 |
| claude-opus-5-5 | dev | 0.754 | 0.782 | 0.103 | 0.76 |
| claude-opus-5-5 | test | 0.756 [0.693, 0.808] | 0.796 | 0.097 | 0.71 |
| ours, E7-S (mean of 3) | test | 0.749 | 0.783 | 0.132 | 0.77 |

Claude Opus 5.5 is the strongest single system on test; E7-S is within its interval on macro-F1 (0.749 vs 0.756) with
higher recall and higher false assurance.
