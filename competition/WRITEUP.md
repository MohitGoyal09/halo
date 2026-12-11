# Partial Credit: open models that tell when a source only partly supports a claim

Team lead: @MohitGoyal09. Team: @MohitGoyal09, @isthatananya. White Circle Halo Competition, track ft-hf.

## What and why

A citation can point to a page that supports only part of a claim: the page names the event but not the year, or
the person but not the role. A yes/no checker has to call that page either "supported" (and pass on a claim the
source does not fully back) or "not supported" (and throw away a source that backs most of it). We post-trained
Qwen3 models with Halo to give a 3-way answer, supported, partially supported or not supported, and to cite the
sentences used.

Input: a claim and the numbered sentences of a web page (up to 20,000 characters). Output:
`{"label": "supported" | "partially_supported" | "not_supported", "evidence": [sentence ids]}`.

## Result

WiCE claim test (Kamoi et al., EMNLP 2023), 358 claims, full web pages. Our system and the base model are scored
with the same judge-runnable command (transformers in the Halo 1.3.1 image, greedy decoding; ours 3 runs, base 1); reference models are
called through their APIs with the same prompt (Claude: Anthropic SDK, effort medium, no fallback model; Gemini:
  temperature 0), one call per claim, 358 of 358 answered.

| System | macro-F1 | accuracy | false assurance | supported recall |
|---|---|---|---|---|
| always "partially supported" (majority class) | 0.250 | 0.601 | 0.000 | 0.00 |
| Qwen3-4B-Instruct-2507 (base, same prompt) | 0.447 | 0.455 | 0.146 | 0.46 |
| Gemini 3.8 Flash | 0.693 | 0.749 | 0.024 | 0.41 |
| Claude Haiku 5.5 | 0.723 | 0.777 | 0.069 | 0.63 |
| Gemini Pro | 0.725 | 0.777 | 0.036 | 0.57 |
| **Partial Credit, E7-S (ours: a vote of 7 open models, see Method)** | **0.749** | **0.783** | 0.132 | **0.77** |
| Claude Opus 5.5 | 0.756 | 0.796 | 0.097 | 0.71 |

False assurance is the share of partly supported or unsupported claims (247 in test) that a system calls
"supported". Supported recall is the share of truly supported claims (111) it calls "supported".

- Against the base model: macro-F1 +0.30, accuracy +0.33, supported recall +0.31, and false assurance 0.146 -> 0.132
  (lower, but not significantly: 33 vs 36 of 247).
- Against frontier models: level with Claude Opus 5.5 on macro-F1 (0.749 vs 0.756; the intervals overlap), above
  Gemini Pro and Claude Haiku 5.5. Opus is safer (false assurance 0.097), and the Gemini models are far more
  cautious (2-4%) but find fewer truly supported claims.
- E7-S runs: 0.748, 0.748, 0.751 (runs 1-2 applied the k=5 vote to the saved member answers of two plain-vote runs;
  run 3 ran the final command end to end). Bootstrap 95% interval of a single run: about +-0.06 (0.688 to 0.800 for run 1).

### One system, a safety dial

The vote has one setting, k, the number of the 7 members that must say "supported". k=5 was fixed on dev before any
test look and is the submitted system. The other settings below are a descriptive look at the same saved test
answers, not a choice made on test (on dev, k=6 gives macro-F1 0.725 and false assurance 0.090).

| k (votes needed for "supported") | false assurance | supported recall | macro-F1 |
|---|---|---|---|
| 4 (plain majority) | 45/247 (18.2%) | 97/111 | 0.751 |
| **5 (submitted)** | 33/247 (13.4%) | 86/111 | 0.748 |
| 6 | 21/247 (8.5%) | 76/111 | 0.745 |
| 7 | 14/247 (5.7%) | 66/111 | 0.730 |
| Claude Opus 5.5 (reference) | 24/247 (9.7%) | 79/111 | 0.756 |

![False assurance against supported recall](figures/dial.png)

- The dial runs along the same trade-off line as Claude Opus 5.5 and Claude Haiku 5.5: at k=6 it says "supported" for
  fewer partly or unsupported claims than Opus (8.5% vs 9.7%) and finds fewer truly supported ones (68% vs 71%). It
  does not beat that line. At the strict end Gemini Pro is better (3.6% false assurance at 57% recall).
- Against Claude Opus 5.5, accuracy is not distinguishable: of 358 claims, 37 are right only for us and 42 only for
  Opus (exact McNemar p = 0.65).
- Agreement works as confidence. When all 7 members say "supported", 66 of 80 claims are truly supported (83%); when
  none does, 172 of 177 are not (97%). The 101 claims with 1 to 6 votes (28%) are the ones to send to a person.
- Evidence: for correct supported or partial answers, the vote's evidence (taken from the earliest member that gave
  the voted label) has F1 0.815 against WiCE's gold sentence sets; single members 0.80-0.84, Claude Opus 5.5 0.85,
  Gemini Pro 0.875.
- Training-seed noise: retraining two members with another seed moved their dev macro-F1 by 0.014 and 0.016
  (0.735 -> 0.721, 0.709 -> 0.725), so single-member differences under about 0.02 are noise.

The numbers are in `results/dial_test.json`.

Reproduce (one GPU; data: the public dataset Rockerleo/partial-credit-wice-eval):

```bash
python -m partial_credit.eval_ensemble --out /tmp/pc_eval        # ours, about 35 minutes on an H100
python -m partial_credit.eval_ensemble --members Qwen/Qwen3-4B-Instruct-2507 --supported-votes 0 --out /tmp/pc_eval   # base
```

## Method

All seven members are Qwen3 models post-trained with Halo on one H100 through Modal (`modal_app.py`), LoRA r=64 on all
projections, lr 1e-4 cosine, packing, max length 8,192, 2 epochs, seed 0, then merged. They differ in what they
learn from:

| Member (public on HF) | Base | Training | Test macro-F1 alone |
|---|---|---|---|
| partial-credit-qwen3-4b | Qwen3-4B | SFT on WiCE train (4,634 claim and subclaim rows), plain answers | 0.711 |
| partial-credit-c6-fact-checks | Qwen3-4B | SFT with fact-by-fact targets: each WiCE subclaim, its label and evidence, then the final label | 0.717 |
| partial-credit-c9-clean | Qwen3-4B | SFT without the 342 training claims whose WiCE label gemini-pro-latest contested (335 rows dropped, not relabelled) | 0.726 |
| partial-credit-c10-fact-checks-clean | Qwen3-4B | fact-by-fact SFT on the same filtered data | 0.761 |
| partial-credit-qwen3-8b | Qwen3-8B | the plain SFT recipe on a larger base | 0.716 |
| partial-credit-grpo | Qwen3-4B | the plain SFT model, then one round of Halo offline GRPO (group relative policy optimization, a reinforcement-learning step; -2 for a false "supported") | 0.726 |
| partial-credit-c8-fact-checks-grpo | Qwen3-4B | the fact-check model, then offline GRPO (-2 false "supported", -1.5 "partial" on an unsupported claim) | 0.765 |

The vote (E7-S): "supported" only if at least 5 of the 7 members say so; otherwise the majority of the members' other
labels, ties to the fact-check member. The threshold 5 was chosen on dev by a rule written before computing it: the
highest dev macro-F1 among thresholds whose dev false assurance is at most the base model's (0.120).

How the score was built, on WiCE dev (349 claims; dev numbers are optimistic because dev was reused):

| Step | dev macro-F1 | dev false assurance |
|---|---|---|
| base model, prompt chosen by a small prompt search | 0.521 | 0.120 |
| SFT, 1 epoch | 0.662 | 0.201 |
| SFT, 2 epochs | 0.704 | 0.162 |
| fact-by-fact targets | 0.735 | 0.218 |
| majority vote of 7 members | 0.738 | 0.150 |
| E7-S: "supported" needs 5 of 7 | 0.740 | 0.115 |

Every system that replaced the previous one had to pass a rule fixed before it ran (at least +0.02 dev macro-F1, and
no more than a set false assurance), and the test set was used only to measure systems already chosen
(`competition/round2.md`, `competition/round3.md`). Two members, the GRPO fact-check model (0.765) and the filtered
fact-check model (0.761), score above the vote alone on test, but both failed the dev rule, so the vote ships.

## Robustness (after submission choices were fixed; rules written first in a pre-registration)

These checks do not change the submitted system or its numbers. Llama and seed runs use the vLLM harness (greedy),
where SFT-v2 scores 0.715 on test.

- Another model family. The same plain SFT recipe on Llama-3.2-3B-Instruct (checkpoint chosen on dev, one test look):
  test macro-F1 0.128 -> 0.712 [0.654, 0.768], the same as Qwen3-4B SFT-v2; false assurance 36/247, recall 81/111.
  With the claim alone or a shuffled page it falls to 0.06, so it reads the page. The recipe is not Qwen-specific.
- Training seeds. Two more seeds of SFT-v2, each with its checkpoint chosen on dev: test macro-F1 0.715, 0.713, 0.727
  (range 0.014). False assurance moves more (41, 45, 52 of 247), so a single model's safety depends on its seed; the
  vote's k sets it explicitly.
- Real fact-check citations. On our 50 Community Notes items (note plus cited page, human labels, 2-class view), the
  vote says "supported" for 1 of 26 partly or unsupported items and finds 14 of 24 supported ones; the base model 1/26
  and 15/24, Claude Opus 5.5 0/26 and 14/24, Claude Haiku 5.5 0/26 and 13/24, Gemini Pro 0/26 and 9/24, MiniCheck-7B
  1/26 and 16/24. Trained only on Wikipedia citations, the vote is not detectably worse there; 50 items cannot rank
  systems, and Claude Opus wrote these claims, so it is not independent. With the claim alone, recall falls to 0/24.

## What did not help (dev)

| Attempt | Best dev macro-F1 | Reading |
|---|---|---|
| Qwen3-8B alone instead of 4B | 0.701 | model size does not move the boundary |
| 3 epochs instead of 2 | 0.686 | overfits; false assurance rises |
| majority vote of 5 samples from one model | 0.690 | pushes answers toward "supported" |
| a second offline GRPO round | 0.699 | lowers false assurance only by losing recall; malformed answers rise |
| 909 synthetic near-miss pages (evidence deleted from train pages) | 0.669 | partial vs supported errors do not fall |
| GRPO with only the -2 penalty on fact-check answers | 0.676 | answers drift to "partial", the label never punished hard |
| filtered labels on a single model | 0.706 | 3 points less false assurance, no macro-F1 gain |
| a 10-member vote | 0.744 at the safety bound | within noise of the 7-member vote; not run on test |

Gold evidence sentences or gold subclaims raised dev accuracy by only about 3 points (not significant), and frontier
models stop near the same score on these labels, so most remaining errors sit on the supported vs partial boundary
of the WiCE labels.

## Data hygiene

- 0 WiCE test claims have word-3-gram Jaccard of 0.5 or more with any training claim or subclaim; 0 test claims come
  from an article in train; 1 test evidence page is identical to a training page. At the sentence level, 22 test
  pages share at least 20% of their long sentences (80+ characters) with some training page, 2 share half or more and
  1 shares all, through different claims about the same subject (`python -m partial_credit.overlap_check`).
- Gemini and Claude saw only the eval prompts as baselines; gemini-pro-latest also read the training claims to decide
  which ones two members drop. No generated text is in any training row; the GRPO rows hold completions sampled from
  our own models; `results/grpo_provenance.json` gives the commands and hashes that rebuild both GRPO files
  byte-for-byte.

## Limits

- One training seed per member; differences under about 3 points of macro-F1 are not reliable.
- The system runs 7 models (about 35 minutes for the 358 test claims on one H100).
- False assurance is lower than the base model's but not significantly, and higher than Claude Opus 5.5's.
- WiCE labels are noisy, and Qwen3 may have seen Wikipedia and WiCE; the ablations show the models read the page,
  but they cannot rule out memorized labels.
- Pages over 20,000 characters are cut (4 of 358 test claims lose a gold sentence).

## Platforms used

- Modal: every GPU job ran on Modal H100s (`modal_app.py`): about a dozen SFT runs and 5 offline GRPO runs across three rounds,
  checkpoint selection, LoRA merges, sampling, every evaluation including the 7-member ensemble, the prompt search
  and the MiniCheck baseline. About 67 USD of credit. We used Modal because Halo's Hopper and vLLM images run there
  unchanged and single-GPU jobs bill only the minutes they run.
- Hugging Face: hosting only: 7 merged models (about 8 GB each, 16 GB for the 8B), the training sets and the eval set.
- Google AI Studio and the Anthropic API: reference baselines, and training-claim filtering with gemini-pro-latest.

## Third-party materials

- Halo (White Circle), release 1.3.1, competition branch at f46dfdbb.
- Qwen/Qwen3-4B-Instruct-2507, revision cdbee75f17c01a7cc42f958dc650907174af0554 (Apache-2.0).
- Qwen/Qwen3-8B, revision b968826d9c46dd6066d109eabc6255188de91218 (Apache-2.0).
- WiCE, github.com/ryokamoi/wice at commit ddeb6c183665e2a20c5f03c5aa07f03888b9870f (annotations ODC-BY; text CC BY-SA
  and Common Crawl terms).
- bespokelabs/Bespoke-MiniCheck-7B, revision 1ed7786bcda3fa1dc35f7c4ed9e3f36b785d33b8 (CC BY-NC 4.0), baseline only.
- gemini-pro-latest, gemini-3.8-flash (Google AI Studio; floating aliases, the API returned no version string),
  claude-opus-5-5, claude-haiku-5-5 (Anthropic API), called on 2026-12-11.
- False Assurance / Following the Checker (Goyal and Bhattacharya, 2026), doi:10.5281/zenodo.24272376: a 50-item
  Community Notes set used as a supplementary check during development (too small to separate models).

## Links

- Models: https://huggingface.co/Rockerleo (the seven partial-credit-* repositories above)
- Training data: https://huggingface.co/datasets/Rockerleo/partial-credit-wice-sft
- Eval data: https://huggingface.co/datasets/Rockerleo/partial-credit-wice-eval
- Code: https://github.com/MohitGoyal09/halo, branch partial-credit
