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
