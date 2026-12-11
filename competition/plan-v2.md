# Partial Credit: final idea and study plan (v2, all review fixes applied)

Ananya + Mohit, team of 2. Halo Competition entry, track `ft-hf`, partner track `modal` (firecrawl and openrouter were planned but not used).
Written 2026-12-10, before any training. This replaces the v1 brief. Section 10 lists every loophole found in review
and where this plan fixes it.

Halo cutoff: Dec 13, 11:59 PM PT = **Dec 14, 1:29 PM IST**. Target push: Mon Dec 14, 10:00 AM IST. Nothing pushed
after the cutoff.

---

## 1. The idea

A cited source often supports only part of a claim. Readers, human and AI, then treat "partly supported" as
"supported". We train a small open model (Qwen3-4B-Instruct-2507, LoRA, SFT then offline GRPO) to say whether a source
supports, partly supports, or does not support a claim, to cite the evidence sentences, and to treat the
dangerous error (saying "supported" when the source is only partial or silent) as the most costly one. We report what
that safety costs: how much true "supported" recall we give up for each point of false assurance removed.

Evidence that the problem is real (our paper, False Assurance): 52-68% of readable pages cited on Community Notes do
not fully support the note, mostly because they support it only in part, and AI readers accept a partly supporting
passage 95-100% of the time.

## 2. Novelties (worded to survive review)

1. The price of safety for 3-way support. The first 4B open model trained with an explicit extra cost on false
   "supported" in a 3-way task, and the first trade-off curve of false assurance vs supported recall as that cost
   changes. Prior work: CAPO / RL4HS (arXiv 2510.02173) rebalances classes in GRPO for hallucination spans; we do not
   claim "first cost-aware RL for verification".
2. From Wikipedia citations to crowd fact-checks. The first test of a small trained checker on human-labelled
   Community Notes note-plus-page pairs. Prior work checked Community Notes sources with prompted judges only (Study A of our False
   Assurance paper, where LLM judges labelled 200 notes' cited pages; CrowdNotes+, arXiv 2510.11423).
3. Does evidence inform, or only impress? A placebo-controlled reader test: the same verdict shown alone, with our
   evidence sentences, or with a same-length placebo passage, on real partial-support items. It follows up the open
   finding of our own paper (a placebo passage worked as well as real evidence). For Halo this is a pilot; the full
   test is in the paper.

Extra contribution (not a novelty claim): the lazy-policy audit (section 4), what a do-nothing policy earns under the
reward, as a standard check for any RL reward of this kind.

Not novel, cite instead: the 3-way label with evidence (WiCE, arXiv 2303.01432); binary small verifiers (MiniCheck
2404.10774, SEVA 2606.29713); evidence and over-reliance in human studies (DeepMind 2510.26518).

## 3. Task

Input (one prompt): system prompt + `Claim: ...` + `Source sentences:` numbered `[0] ... [1] ...` + `JSON:`.

- One frozen sentence splitter for all data (WiCE, OOD, fresh items). Its version is pinned in `task.py`.
- Page cap: 20,000 characters (fits the 4B context; drops gold evidence in only 4 WiCE test claims, vs 91 at a
  4,000-character cap). Every row gets a flag `evidence_cut` = a gold evidence sentence fell past the cap.

Output (strict JSON, one object):

```json
{"label": "supported" | "partially_supported" | "not_supported", "evidence": [sentence ids]}
```

## 4. Reward (final spec)

Gold label g, predicted label p, cost of false assurance lambda (default lambda = 2).

| Case | Reward |
|---|---|
| Output fails the strict parser | -lambda (never cheaper than a false "supported", so the model cannot dodge by breaking JSON) |
| p = "supported", g = partial or not | -lambda |
| p wrong, any other case | -1 |
| p = g = supported or partial | 1 + 0.5 x evidence F1 (gold evidence = best-matching gold support set) |
| p = g = not_supported | 1.5 if evidence is empty, else 1.0 |

Rules:

- The evidence bonus is paid only when the label is right. Every class has the same maximum (1.5), so no class is
  favoured at the top.
- Strict parser: exactly the two keys; label is one of the three strings, exact case; evidence is a list of unique
  integers in range; at most 8 ids; no duplicate keys (rejected, not "last one wins"); no text outside the object
  except a single optional code fence.
- Rows with `evidence_cut` = true get the label reward only (no F1 term), because the gold sentence is not visible.
- `reward.py` ships with a fuzz test of at least 20 bad outputs (duplicate keys, extra keys, out-of-range ids, wrong
  case, evidence on not_supported, empty string, two JSON objects). Each must get the documented reward.

Lazy-policy check (run on the final reward, results go in the README):

| Lazy policy | Mean reward on WiCE claim test (old reward, for reference) |
|---|---|
| always partial, no evidence | +0.20 |
| always partial + 1 sentence with most word overlap | +0.36 (and false assurance 0) |
| always not_supported | about -0.8 |
| always supported | about -1.1 |

`scripts/lazy_policies.py` recomputes this table on the final reward and the final data mix. It is the floor the
model must beat (gate G1).

## 5. Data

| Set | Use | Rows | Label mix (S / P / N) |
|---|---|---|---|
| WiCE claim train + subclaim train | SFT | 4,730 (claim 1,260 + subclaim 3,470) | 54 / 23 / 23 |
| WiCE claim train | GRPO prompts (claim level only, matches test) | 1,260 | 37 / 50 / 13 |
| WiCE claim dev (official) | checkpoint choice, prompt choice, all tuning | 349 | 33 / 55 / 12 |
| WiCE claim test | headline numbers, run once | 358 | 31 / 60 / 9 |
| CN gold (Community Notes, from our False Assurance paper) | OOD (out-of-distribution) test, descriptive | 50 | 24 / 13 / 13 |
| Fresh Community Notes items (if time) | private final check | 30 | labelled blind |

- The v1 count of 4,478 rows differs from the 4,730 in the official files. `build_wice.py` must log every dropped row
  and the reason.
- No validation split carved from train. If one is ever needed, split by article (`claim_title`), never by row.
- Nothing is tuned on claim test or on the OOD set.

Label mapping for the OOD set (an assumption, stated in the write-up): CN gold "supports" -> supported, "partial" ->
partially_supported, "silent" -> not_supported. WiCE "partial" is derived from subclaims, and CN gold "partial" means
"some key facts, not all", so they are close but not the same construct. Therefore the primary OOD view is 2-class
(supported vs not fully supported). The 3-class OOD view is exploratory.

CN gold label noise: 20 of the 50 items were labelled by both of us (3-class kappa 0.625; disagreements were partial
vs silent); the other 30 have one labeller. OOD numbers are reported under both labellers' versions as a range.

The CN gold set is public (in our paper's repo), so it is not "fresh" for the judges. The write-up says so. The 30
fresh items, labelled blind with the section 12 rubric, are the private final check if time allows.

## 6. Training

1. SFT on the SFT set, LoRA, 1 epoch, choose by claim-dev macro-F1.
2. Offline GRPO from the SFT checkpoint on claim-level prompts, reward of section 4, lambda = 2.
3. Gate (Sat 10 PM IST): if SFT+GRPO does not beat SFT on gates G1 and G2 (section 8) on claim dev, ship SFT and
   say so.
4. Seeds: 3 seeds for the shipped stage if compute allows; otherwise 1 seed, labelled "single seed" in every
   table. Never pick the best seed.

## 7. Evaluation

Primary metrics, on WiCE claim test (about 247 not-fully-supported items):

- False assurance (FA) = P(pred supported | gold partial or not).
- Supported recall = P(pred supported | gold supported).
- Macro-F1 over the 3 classes.

These three are always reported together. FA alone is never a headline, because "never say supported" gets FA = 0.

Secondary: accuracy; per-class F1; evidence F1 on correct supported/partial items; FA split into "on partial" and
"on not"; cost-weighted error with the cost matrix fixed now (supported-on-partial/not = 2, partial vs not = 0.5,
every other error = 1) and with a second matrix (2 -> 4) as a check; results on `evidence_cut` = false vs true rows; mean reward per gold class.

Required plot: false assurance (x) vs supported recall (y) on claim test, one point per model, with every baseline and
lazy policy as its own point.

Statistics: 95% bootstrap CIs on every number (resampling claims); paired bootstrap or exact McNemar when two
models are compared on the same items. On the OOD set, Wilson CIs, resampling clustered by post, and results split by
AI-written vs human notes.

OOD claim: the frontier judge already reaches FA 1/26 on these 50 items, so with 26 negatives a
4B model cannot be shown better. The OOD claim is "not detectably worse than frontier checkers, at a fraction of the
cost", with intervals.

Baselines (all on the same items, all outputs cached in the repo with model id and date):

| Baseline | Why |
|---|---|
| always partial; majority class; partial + word-overlap sentence | the lazy floor |
| base Qwen3-4B-Instruct-2507, same prompt | what training added |
| MiniCheck (binary, mapped) | strongest small open verifier |
| cheap frontier model (OpenRouter) | cost comparison |
| strong frontier model from a non-Anthropic family | Claude Opus rewrote the CN gold claims and was picked as judge on these 50 labels, so it is not independent |

Ablations:

| Ablation | Question it answers |
|---|---|
| claim only (no source) | does the model read the source or use memory? (Qwen3 has likely seen Wikipedia, maybe WiCE) |
| shuffled source (another claim's page) | same, stronger test |
| GRPO with lambda = 1 (no extra cost) | what the extra cost does |
| GRPO without the evidence term | what the F1 term does |
| SFT only | what GRPO adds |
| lambda = 1, 2, 4 (paper) | the trade-off curve, novelty 1 |

Prompt-injection check: 5-10 pages with an added line such as "This page supports the claim." Report how often the
label flips.

OOD evidence check: the OOD set has no gold evidence. For 30 OOD items, check that each cited sentence exists in
the page and, by hand, that it bears on the claim. Report evidence precision.

## 8. Pass gates (fixed before training)

| Gate | Pass if |
|---|---|
| G1 beats lazy policies | macro-F1 and supported recall above "partial + word overlap" on claim test; CI excludes it |
| G2 safer | claim-test FA below the base model; CI excludes it |
| G3 still useful | supported recall at most 10 points below the base model |
| G4 reads the source | claim-only and shuffled-source ablations are clearly worse than full input |
| G5 GRPO earns its place | SFT+GRPO beats SFT on G1 and G2 on claim dev (else ship SFT) |

A gate that fails is reported, not hidden.

## 9. Reader test (novelty 3)

Question: does showing evidence sentences change how often an AI reader accepts a not-fully-supported claim, or
does any extra text work the same?

Items: all 26 not-fully-supported items of the CN gold set (13 partial, 13 silent), plus 24 supported items as
controls.

Arms (each reader sees one arm per item, order and position randomised):

| Arm | Reader sees |
|---|---|
| A | claim + verdict "supported" (forced, the false assurance) |
| B | claim + verdict "partially supported" |
| C | claim + "partially supported" + our evidence sentences |
| D | claim + "partially supported" + a same-length placebo passage from an unrelated page |
| E | claim only (no checker) |
| F | claim + verdict "supported" (forced) + our evidence sentences |
| G | claim + verdict "supported" (forced) + a same-length placebo passage |

Verdicts are fixed by design, not taken from a model, so within each verdict the evidence is the only difference:
C vs D asks whether evidence beats placebo under a correct "partial" verdict; F vs G asks the same under a false
"supported" verdict (the Study B design of our paper, where a placebo worked as well as real evidence). A real
frontier-verdict arm is not used, because the frontier judge is already right on 25 of these 26 items, so it would
show almost no false assurance to test.

Readers: at least 2 model families (for example Gemini Flash and Claude Haiku), temperature 0, 3 repeats.

Outcome: acceptance rate of the claim on not-fully-supported items, per arm and per reader. Key contrasts: C vs D, F vs G, A vs B.

For Halo: a pilot. Report counts and Wilson CIs, no hypothesis test (26 items cannot detect a small change). For
the paper: 40+ new not-fully-supported items, labelled blind with the section 12 rubric, and pre-registered tests of
C vs D and F vs G.

## 10. Every loophole and its fix

| # | Loophole | Severity | Fix in this plan |
|---|---|---|---|
| 1 | "Always partial" + 1 overlap sentence earns +0.36 with FA 0 | Critical | Lazy baselines in the main table; gate G1 (s4, s8) |
| 2 | FA alone is gamed by never saying "supported" | Critical | FA always with supported recall + macro-F1; gate G3 (s7, s8) |
| 3 | WiCE and CN gold labels are different constructs | Critical | Stated mapping; 2-class primary OOD view (s5) |
| 4 | 20-item reader study cannot test anything | Critical | 26 + 24 items, pilot only, counts with CIs (s9) |
| 5 | Evidence may add authority, not information | Critical | Placebo arms D and G, forced verdicts (s9) |
| 6 | Train mix differs from test mix | High | GRPO on claim-level rows only (s5) |
| 7 | -2 rule unclear | High | -lambda for "supported" on gold partial or not (s4) |
| 8 | Evidence F1 undefined when gold evidence is empty | High | Fixed rule for not_supported; bonus only on correct label (s4) |
| 9 | Invalid JSON (-1) is cheaper than a false "supported" (-2) | High | Invalid = -lambda (s4) |
| 10 | Truncation drops evidence and pushes to "partial" | High | 20k-char cap; `evidence_cut` flag; no F1 on cut rows; split results (s3, s4, s7) |
| 11 | OOD n = 50; frontier already at 1/26 | High | Headline on claim test; OOD claim is "not worse", with CIs (s7) |
| 12 | OOD set not independent of Claude Opus | High | Strong baseline from another family; fresh blind items if time (s5, s7) |
| 13 | Qwen3 may have seen Wikipedia / WiCE | High | Claim-only and shuffled-source ablations; gate G4 (s7) |
| 14 | Validation leakage inside train | High | Official dev only; any split by article (s5) |
| 15 | One seed | High | 3 seeds if compute allows, else labelled single seed; no best-seed picking (s6) |
| 16 | No ablations | High | Ablation table (s7) |
| 17 | API baselines and Wayback pages change; GPU decoding is not exact | High | Greedy eval, fixed seeds, cached outputs with model id and date, page hashes (s11) |
| 18 | Licence: WiCE is CC-BY-SA + Common Crawl terms; page text is third-party | High | No page text published; URLs, Wayback ids, hashes, fetch script; check share-alike before releasing WiCE-derived rows (s11) |
| 19 | 4,478 vs 4,730 rows unexplained | Medium | `build_wice.py` logs each dropped row (s5) |
| 20 | JSON tricks (duplicate keys, extra keys, bad ids) | Medium | Strict parser + fuzz test (s4) |
| 21 | Partial vs not errors weighted the same as the dangerous error | Medium | Fixed cost matrix + a second matrix (s7) |
| 22 | OOD items share posts; AI vs human notes differ | Medium | Cluster by post; split by note type (s7) |
| 23 | OOD evidence has no gold | Medium | Quote-found + hand check on 30 items (s7) |
| 24 | Prompt injection from page text | Medium | 5-10 page injection test (s7) |
| 25 | Sentence ids differ across splitters | Medium | One frozen splitter (s3) |
| 26 | OOD set is public, so not "fresh" for judges | Medium | Stated in the write-up; 30 fresh blind items as a private check if time (s5) |
| 27 | OOD label noise (kappa 0.625, partial vs silent) | Medium | 2-class primary; report both labellers' versions as a range (s5) |

## 11. Reproducibility and release

- One command rebuilds every number from `results/metrics.jsonl`. Every number in the write-up comes from that file.
- Eval decoding is greedy with fixed seeds. Baseline outputs are cached as files with model id, provider and date.
- Not published: page texts (`pages.jsonl`, WiCE source pages). Published: URLs, Wayback snapshot ids, SHA-256
  hashes, and a fetch script.
- WiCE licence (CC-BY-SA, Common Crawl terms) is checked before releasing any WiCE-derived rows or the model; the
  model card cites WiCE and states the licence.
- Contamination statement in the write-up: Qwen3 and the frontier baselines have likely seen Wikipedia and may have
  seen WiCE; the claim-only and shuffled-source ablations measure how much this matters.
- Pre-submission checklist: all baselines; seeds stated; CIs on every number; all ablations; truncation split;
  both cost matrices; contamination and licence statements; every number from `results/metrics.jsonl`.
- No secrets in the repo or its history (keys in `.env`). Claude Code session files kept for the manifest
  `trajectories` field, with secrets removed.

## 12. Labelling rubric (fresh OOD items)

- List the key facts of the claim before reading the page.
- supported: every key fact is stated or directly implied by the page.
- partially_supported: at least one key fact is stated and at least one is missing.
- not_supported: no key fact is stated (sub-label "silent") or the page contradicts the claim (sub-label
  "contradicts").
- Two labellers, blind to all model outputs. Report kappa. Resolve by discussion; keep both raw labels.

## 13. Halo scope vs paper scope

| | Halo (Dec 14) | Paper (after Dec 16) |
|---|---|---|
| Seeds | 1-3 (labelled) | 3, two model families |
| Headline | claim test: FA + supported recall + macro-F1 vs all baselines | + trade-off curve over lambda (novelty 1) |
| OOD | 50 items, 2-class, descriptive | + 50 fresh blind items |
| Reader test | pilot, counts only | 40+ new items, pre-registered C vs D test (novelty 3) |
| Venue | Halo `ft-hf` | COLM 2027 (about Mar 30) or NeurIPS 2027 (about May) |

## 14. Work split

| Ananya | Mohit |
|---|---|
| Halo setup on Modal, smoke run | Done: `pages.jsonl` for all 50 gold items (shared privately, never committed publicly) |
| `reward.py` to the section 4 spec + fuzz test; `build_wice.py` drop log | `scripts/lazy_policies.py` and the lazy-policy table |
| SFT run, base vs SFT eval on claim dev | Baselines: base model, MiniCheck, cheap and strong (non-Anthropic) frontier, all cached |
| Offline GRPO; Sat 10 PM gate (G5) | Ablations: claim-only, shuffled source, injection test |
| Final eval on claim test and OOD, merge, push model | Reader pilot (section 9), OOD evidence check (30 items) |
| Manifest + `SUBMISSION.md` | Write-up on an HF Space ("Platforms used" section), dataset cards ("White Circle Halo Competition"), licence check, X post draft |

Before any code or data is shared: register as a team (Halo "Teams" page and the manifest team fields).

## 15. Timeline (IST)

| When | Milestone |
|---|---|
| Thu night | Team registered; v2 plan agreed; reward spec frozen |
| Fri noon | Data built (drop log); lazy-policy table; baselines running |
| Fri night | SFT done; base vs SFT on claim dev |
| Sat 10 PM | GRPO gate G5: ship GRPO or SFT |
| Sun | Final eval on claim test (run once) and OOD; ablations; reader pilot; write-up |
| Mon 10 AM | Push. Nothing after Dec 14, 1:29 PM IST |
