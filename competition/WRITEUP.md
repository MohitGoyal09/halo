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
| Partial Credit, E7-S (ours: a vote of 7 open models, see Method) | 0.749 | 0.783 | 0.132 | 0.77 |
| Claude Opus 5.5 | 0.756 | 0.796 | 0.097 | 0.71 |
| Bespoke-MiniCheck-7B (yes/no only, so no 3-way score) | - | - | 0.154 | 0.78 |

False assurance is the share of partly supported or unsupported claims (247 in test) that a system calls
"supported". Supported recall is the share of truly supported claims (111) it calls "supported".

- Against the base model: macro-F1 +0.30, accuracy +0.33, supported recall +0.31, and false assurance 0.146 -> 0.132
  (lower, but not significantly: 33 vs 36 of 247).
- Against frontier models: statistically level with all of them on 3-way agreement. Paired bootstrap of the macro-F1
  difference (ours minus theirs): Claude Opus 5.5 -0.008 [-0.071, +0.050], Gemini Pro +0.023 [-0.028, +0.070], Claude
  Haiku 5.5 +0.025 [-0.026, +0.077] (1,000 resamples, seed 0); paired McNemar on accuracy: p = 0.65, 0.91 and 0.90. On dev the order is
  reversed (ours 0.740, Opus 0.754, Gemini Pro 0.751, Haiku 0.744), so no ranking among these four is claimed.
- On safety we are worse than the cautious models: paired exact tests on false "supported" give p < 0.001 against
  Gemini Pro (27 vs 3 claims only one system gets wrong) and p = 0.002 against Claude Haiku 5.5 (21 vs 5); against
  Claude Opus 5.5 p = 0.12 (18 vs 9). Our edge is recall: we find more truly supported claims than any of them.
- Against MiniCheck-7B (a binary checker) on its own yes/no axis: false assurance 33 vs 38 of 247, supported recall 86
  vs 87 of 111, so the two are level there; MiniCheck cannot tell partial from unsupported.
- Per class (run 1): F1 supported 0.748, partially supported 0.819, not supported 0.676. Only 32 test claims are not
  supported, and that class carries most of the macro-F1 noise.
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
- Agreement works as confidence at the extremes. When all 7 members give the same label (233 claims), the vote is right
  on 87.6%; on the other 125 it is right on 60.8%. When all 7 say "supported", 66 of 80 claims are truly supported;
  when none does, 172 of 177 are not. Between 1 and 6 votes the rate is not monotone (for example 11 of 23 at 4 votes,
  10 of 17 at 6), so only full agreement and full disagreement should be read as confidence.
- The macro-F1 differences between neighbouring k (0.751, 0.748, 0.745) are smaller than the change between our two
  distinct runs (0.004), so read the dial for false assurance and recall, not for macro-F1.
- Evidence: the submitted vote outputs labels only. If its evidence is taken from the earliest member that gave the
  voted label (a rule fixed before scoring), F1 on correct supported or partial answers is 0.815 against WiCE's gold sentence sets; single members 0.80-0.84, Claude Opus 5.5 0.85,
  Gemini Pro 0.875.
- Training-seed noise: retraining two members with another seed moved their dev macro-F1 by 0.014 and 0.016
  (0.735 -> 0.721, 0.709 -> 0.725), and single members move about 0.03 (SD) between dev and test, so single-member
  differences under about 0.03 are noise.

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
no more than a set false assurance), and no checkpoint, member or k was chosen on test. Test results of earlier
systems were seen during development, though: the shipped SFT model's test score before round 2, an exploratory GRPO
test run, and the plain vote E7 (test macro-F1 0.756, false assurance 45/247) before the strict vote E7-S was written
down; E7-S was added because E7 did not lower false assurance, with its k then chosen on dev only. About 30 systems or
variants were scored on claim test in total (members, baselines, lazy policies, ablations, robustness runs); only E7-S
and the reference models carry the claims here (`competition/round2.md`, `competition/round3.md`). Two members, the GRPO fact-check model (0.765) and the filtered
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
![Seeds versus training views, on WiCE and on SciCiteVal](figures/views_seeds.png)

- Diversity, not the number of models. A vote of 3 seeds of one recipe (SFT-v2) scores 0.713 on test, no better than
  its members (0.713-0.727). A vote of 3 different training views (SFT-v2, fact-by-fact C6, filtered C9; all 4B, same
  epochs and seed) scores 0.747, +0.034 over the seed vote (paired bootstrap 95% [+0.013, +0.057]) and +0.021 over its
  best member. The pre-registered dev prediction (+0.02) was missed by 0.001 (dev +0.019), so this is a confirmed
  direction, not a clean pass.
![Selective prediction: accuracy against coverage, with Claude Opus on the same claims](figures/selective.png)

- Selective prediction and cost. Answering only when at least 6 of 7 members give the same label covers 76% of claims
  at 84.9% accuracy (78.3% on all). As a probability, agreement is overconfident (ECE 0.116; AUROC 0.69 for telling
  right from wrong). Cost per claim: about $0.0027 for the 7-model vote with vLLM (each member timed end to end on one
  H100 at Modal's list price, start-up and loading included; $0.007 with the batch-4 judge script), $0.0007 for one member, $0.0166 for Claude Opus 5.5 and $0.0005 for Claude Haiku 5.5 (logged
  tokens at list price).
- Real fact-check citations. On our 50 Community Notes items (note plus cited page, human labels, 2-class view), the
  vote says "supported" for 1 of 26 partly or unsupported items and finds 14 of 24 supported ones; the base model 1/26
  and 15/24, Claude Opus 5.5 0/26 and 14/24, Claude Haiku 5.5 0/26 and 13/24, Gemini Pro 0/26 and 9/24, MiniCheck-7B
  1/26 and 16/24. Treat this as an anecdote: 50 items (40 note clusters) cannot rank systems, every system is near 0
  false assurance, our recall is lower than on WiCE (14/24 vs 0.77), the labels are our own, and Claude Opus wrote these
  claims, so it is not independent. With the claim alone, recall falls to 0/24, so the page is read.

## Where the errors are

![Confusion matrix of the vote on WiCE test](figures/confusion.png)

The vote makes 78 errors on the 358 test claims. 55 sit on the supported/partial boundary: 31 partly supported claims
called supported (the false-assurance cases) and 24 supported claims called partial.

**False assurance is a "one missing fact" problem.** WiCE builds each claim's label from its sub-facts (subclaims). Of
the 215 partly supported test claims, 119 miss exactly one sub-fact and 96 miss two or more. The vote calls 23.5% of the
first group supported but only 3.1% of the second, and every frontier model shows the same pattern (Claude Opus 19.3%
vs 1.0%, Claude Haiku 14.3% vs 0%, Gemini Pro 7.6% vs 0%). The hard case is noticing the single detail the page does not
state; the cautious frontier models do this more often than our vote.

![Partly supported claims called supported, by how many sub-facts are missing](figures/needle.png)

26 of the 78 errors are also wrong for Claude Opus, Gemini Pro and Claude Haiku. These are either needles every system
misses or contested labels; a blind two-person audit of 100 test items (prepared) will tell which.

## Paper round (after submission; each rule written before its result, see paper/PREREG.md)

None of these change the submitted system or its numbers.

- Few-shot frontier baselines (3 fixed training examples): Claude Opus 5.5 0.756 -> 0.763, Gemini Pro 0.725 -> 0.729,
  Claude Haiku 5.5 0.723 -> 0.717 on test. Paired against our vote, all intervals still contain zero (few-shot Opus
  -0.016 [-0.070, +0.042], McNemar p = 0.40).
- Size without training: Qwen3-30B-A3B-Instruct (about 7x our base) scores 0.484 on test and calls 49% of partly or
  unsupported claims supported. Training, not size, closes the gap.
![SciCiteVal: wrong citations accepted as supported, by error type](figures/scicite_errors.png)

- Scientific citations (SciCiteVal, 1,034, 2-class): the vote reaches 0.812 accuracy (Claude Haiku 0.831, Gemini Pro
  0.828), but the untrained base already scores 0.799, so the training gain outside Wikipedia is small. The weak point
  is a subtly twisted citation (reversed meaning 10/58, swapped concept 30/143 accepted, against 1 and 3 for Gemini Pro);
  unrelated evidence is never accepted. Training on 447 one-fact rewrites of training claims cut twisted-citation
  errors from 63 to 41 of 243 with unchanged recall, but missed our WiCE dev floor by 0.0002, so it is not adopted.
![Training claims where two labellers both disagree with WiCE, against chance](figures/label_noise.png)

- Label noise: on the 1,231 training claims, a cross-fitted vote (members never trained on the claim's article) and
  Gemini Pro disagree with WiCE on the same 166 claims, against 92 expected by chance, and pick the same other label on
  161 of them. Both are language models and both saw our prompt, which calls a false "supported" the worst
  mistake and so pushes toward "partial"; with the plain view alone (no Gemini-filtered data) the overlap is 174 vs 96
  expected. The one-missing-fact pattern above is a rival explanation, so a blind human audit (prepared) is needed.
- Negative results: adding a Llama-3.2-3B member to the vote did not help on dev (0.733 vs 0.740); Phi-4-mini did not
  learn the answer format under the recipe; one model distilled from the cross-fitted vote scored 0.690 on dev, below
  the plain model (0.704).

## Related work

- 3-way support with evidence: WiCE (Kamoi et al., 2023, arXiv:2303.01432) defines the task and data. Fine-grained
  citation evaluation with full, partial and no support: Zhang et al. (2024, arXiv:2406.15264); AttrScore (Yue et al.,
  2023, arXiv:2305.06311); SemanticCite (2025, arXiv:2511.16198).
- Small grounding checkers: MiniCheck (Tang et al., 2024, arXiv:2404.10774) and similar binary verifiers fold
  "partial" into "not supported".
- Class-aware RL for verification: RL4HS (2025, arXiv:2510.02173) rebalances rewards for hallucination spans; our
  offline GRPO cost on false "supported" is in the same family.
Our searches (December 2026) were bounded and do not show that no one has done this.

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
- Baselines are not symmetric. Our models learn from 4,634 in-distribution WiCE rows, while the frontier models answer
  zero-shot with a prompt searched on dev for the Qwen3-4B base, with no few-shot examples and no tuning of their own.
  Gemini was re-run with a 4,096-token cap and logged usage to rule out truncation: same score (0.725), answers of at
  most 32 tokens; Gemini Flash gave 0.703 on that re-run (0.693 before), run-to-run noise at temperature 0.
- One dataset and one domain (WiCE: English Wikipedia citations). The Community Notes check is 50 items.
- WiCE label noise is not yet measured. gemini-pro-latest disputes 342 of 1,231 training labels (218 of 452 "supported"
  claims it calls partial), and all strong systems stop near 0.75, which fits label noise but does not prove it; a
  blind two-person audit of 100 test items is prepared and not yet run.
- What is new is narrow: 3-way support with evidence comes from WiCE, small checkers exist (binary), and the vote is a
  plain threshold. The contribution is the measurement: a trained open system at the frontier's level on the
  supported/partial boundary, its safety dial, and where it fails.
- The system runs 7 models (about 35 minutes for the 358 test claims on one H100).
- False assurance is lower than the base model's but not significantly, and higher than Claude Opus 5.5's.
- WiCE labels are noisy, and Qwen3 may have seen Wikipedia and WiCE; the ablations show the models read the page,
  but they cannot rule out memorized labels.
- Pages over 20,000 characters are cut (4 of 358 test claims lose a gold sentence).

## Platforms used

- Modal: every GPU job ran on Modal H100s (`modal_app.py`): about a dozen SFT runs and 5 offline GRPO runs across three rounds,
  checkpoint selection, LoRA merges, sampling, every evaluation including the 7-member ensemble, the prompt search
  and the MiniCheck baseline. About 67 USD of credit. We used Modal because Halo's Hopper and vLLM images run there
  unchanged and single-GPU jobs bill only the minutes they run. The later robustness runs (Paper round) brought the total
  to about 105 USD.
- Firecrawl: search during the project, not part of the trained system: prior-work search on three-way support and
  citation checking, the dataset search that found SciCiteVal (our second benchmark), and checking Modal's GPU price for
  the cost analysis. A few dozen credits. We used it because one call returns web, paper and Hugging Face dataset
  results together.
- Lovable: built and published a reader version of this writeup (https://screenshot-perfect-article.lovable.app/) from the same
  Markdown, with every number unchanged. Free plan. We used it to get a readable page with a contents sidebar quickly.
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
- Project page: https://huggingface.co/spaces/Rockerleo/partial-credit
- Reader version (Lovable): https://screenshot-perfect-article.lovable.app/
- Article: https://huggingface.co/blog/Rockerleo/partial-credit
