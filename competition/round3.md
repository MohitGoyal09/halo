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
