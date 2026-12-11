# Partial Credit: a 4B checker for when a source only partly supports a claim

Team lead: @MohitGoyal09. Team: @MohitGoyal09, @isthatananya. White Circle Halo Competition, track ft-hf.

## What and why

A citation can point to a page that supports only part of a claim: the page names the event but not the year, or
the person but not the role. A yes/no checker has to call that page either "supported" (and pass on a claim the
source does not fully back) or "not supported" (and throw away a source that backs most of it). We post-trained
Qwen3-4B-Instruct-2507 with Halo to give a 3-way answer, supported, partially supported or not supported, and to
cite the sentences it used.

Input: a claim and the numbered sentences of a web page (up to 20,000 characters). Output:
`{"label": "supported" | "partially_supported" | "not_supported", "evidence": [sentence ids]}`.

## Method

- Data: WiCE (Kamoi et al., EMNLP 2023), Wikipedia claims with the web pages they cite, labelled at claim and
  subclaim level with supporting sentences. Training: WiCE train, claim and subclaim rows, 4,634 rows after
  dropping rows over the token budget (63), rows with no gold evidence set visible within the page cut (31) and
  rows whose claim text appears in dev or test (2); public as Rockerleo/partial-credit-wice-sft. Eval: WiCE claim
  dev (349) for every choice, WiCE claim test (358) for the final numbers only.
- Prompt: chosen by a small prompt search on dev (2 rounds, 8 prompts; base model, binary checks per answer).
- Training: Halo SFT, LoRA r=64 on all projections, lr 1e-4 cosine, packing, max length 8,192, 2 epochs, one H100
  on Modal. The shipped model is checkpoint 140 (best dev macro-F1), merged into the base.
- Explored, not shipped: offline GRPO on top of SFT with a reward that costs -2 for a false "supported" (false
  assurance: calling a partly supported or unsupported claim "supported"), -2 for a malformed answer, -1 for other
  wrong labels, and for a correct answer +1, plus 0.5 x evidence F1 on supported and partial claims. Before
  training we set a gate: GRPO ships only if its dev false assurance is lower than SFT's with the confidence
  interval clear of SFT's value. The gate failed, so we shipped SFT.

## Results

WiCE claim test, 358 claims, greedy decoding, transformers in the Halo 1.3.1 image, single training seed, mean of
3 repeats (ours 0.711 / 0.718 / 0.718: batched GPU decoding changed one answer; the base was identical).
Reproduce (one GPU, about 5 minutes per model; data: the public dataset Rockerleo/partial-credit-wice-eval):

```bash
python -m partial_credit.eval_hf --model Rockerleo/partial-credit-qwen3-4b --out /tmp/pc_eval   # ours
python -m partial_credit.eval_hf --model Qwen/Qwen3-4B-Instruct-2507 --out /tmp/pc_eval         # base
```

Training: `modal run modal_app.py::sft --run sft-v2 --epochs 2` runs Halo's `scripts/training/sft.py` on
`configs/sft.yaml` (seed 0); `modal run modal_app.py::merge --run sft-v2/checkpoint-140` merges the shipped
checkpoint.

| System | macro-F1 | accuracy | false assurance | supported recall |
|---|---|---|---|---|
| always "partially supported" (majority class) | 0.250 | 0.601 | 0.000 | 0.00 |
| Qwen3-4B-Instruct-2507 (same prompt) | 0.447 | 0.455 | 0.146 | 0.46 |
| **Partial Credit (ours)** | **0.716** | **0.742** | 0.182 | **0.77** |

False assurance is the share of partly supported or unsupported claims that a model calls "supported" (247 such
claims in test). Supported recall is the share of truly supported claims it calls "supported" (111).

What this shows:
- Macro-F1 rises by 27 points and supported recall by 31 points (paired exact McNemar p < 0.001 on recall).
- False assurance does not improve at greedy decoding: 18.2% against 14.6% for the base. The base model is
  conservative: it says "supported" less often, so it misses more true support and also makes fewer false
  assurances. Our model is far better at the 3-way task, but it is not safer by this measure.
- Other measurements, all in `results/` (exploratory). These were scored with our vLLM serving harness
  (`modal_app.py`), where the shipped SFT model scores macro-F1 0.715 and false assurance 0.182 on the same test
  set; compare them with those values, not with the table:
  - Bespoke-MiniCheck-7B (binary): false assurance 0.154, supported recall 0.78. Ours matches it at greedy (no
    significant difference), with a 3-way label and evidence on top.
  - Offline GRPO on the shipped SFT model, scored on test after the ship decision: macro-F1 0.730, false assurance
    0.150. The difference from SFT is not significant after correcting for the number of systems we compared.
  - A decision threshold on P(supported), fixed on dev after we saw greedy false assurance rise: false assurance
    0.101 at supported recall 0.58 on test. The drop against the base is not significant (paired exact McNemar
    p = 0.10, 10 vs 20 discordant claims).
  - With the page removed or replaced by another claim's page, macro-F1 falls to 0.05-0.08: the model reads the
    page.
  - Giving the model gold evidence sentences, or gold subclaims, raised dev accuracy by only about 3 points
    (not significant), so finding the evidence is not the main source of error. Most errors are between
    neighbouring labels (partial vs supported, partial vs not supported).

## Round 2: what did not help (dev)

After the first results we pre-registered five more attempts and a rule (`competition/round2.md`): replace the
shipped model only if dev macro-F1 rises by at least 0.02 without more false assurance. None passed:

| Attempt | Best dev macro-F1 | Reading |
|---|---|---|
| same recipe (reference) | 0.704 | |
| Qwen3-8B instead of 4B | 0.701 | a model twice the size does not help |
| 3 epochs instead of 2 | 0.686 | overfits; false assurance rises |
| majority vote of 5 samples | 0.690 | pushes answers toward "supported" |
| a second offline GRPO round | 0.699 | lowers false assurance only by losing recall; malformed answers rise |
| 909 synthetic near-miss pages (evidence deleted from train pages) | 0.669 | the partial vs supported errors do not fall; partial vs not doubles |

Together with the gold-evidence and gold-subclaim checks, this points to the supported vs partial boundary in the
labels, not to capacity, training length, decoding or evidence retrieval.

## Data hygiene

- 0 WiCE test claims have word-3-gram Jaccard of 0.5 or more with any training claim or subclaim; 0 test claims
  come from an article in train; 1 test evidence page is identical to a training page
  (`python -m partial_credit.overlap_check`).
- Every choice (prompt, checkpoint, ship decision) used dev; test was used for no selection. The ship decision was
  committed (`results/shipped_choice.json`) before the shipped model was first run on test. The table above is
  a separate re-measurement with the judge-runnable script.

## Limits

- One training seed; differences under about 3 points of macro-F1 are not reliable.
- WiCE labels are noisy, and Qwen3 may have seen Wikipedia and WiCE. Our ablations show the model reads the page,
  but they cannot rule out memorized labels.
- Pages over 20,000 characters are cut (4 of 358 test claims lose a gold sentence).
- We did not run frontier-model baselines.

## Platforms used

- Modal: every GPU job ran on Modal H100s (`modal_app.py`): SFT runs (1 and 2 epochs), checkpoint selection, LoRA
  merges, sampling and offline GRPO, all evaluations, the prompt search, label probabilities and the MiniCheck
  baseline. About 20 USD of credit in total. We used Modal because Halo's Hopper and vLLM images run there
  unchanged, and short single-GPU jobs cost only the minutes they run.
- Hugging Face: hosting only (no compute): the merged model (about 8 GB), the training set (4,634 rows) and the
  eval set (349 dev and 358 test claims).

## Third-party materials

- Halo (White Circle), release 1.3.1, competition branch at f46dfdbb.
- Qwen/Qwen3-4B-Instruct-2507, revision cdbee75f17c01a7cc42f958dc650907174af0554 (Apache-2.0).
- WiCE, github.com/ryokamoi/wice at commit ddeb6c183665e2a20c5f03c5aa07f03888b9870f (annotations ODC-BY; text
  CC BY-SA and Common Crawl terms).
- bespokelabs/Bespoke-MiniCheck-7B, revision 1ed7786bcda3fa1dc35f7c4ed9e3f36b785d33b8 (CC BY-NC 4.0), baseline
  only.
- False Assurance / Following the Checker (Goyal and Bhattacharya, 2026), doi:10.5281/zenodo.24272376: a 50-item
  Community Notes set we used as a supplementary check (accuracy 0.66 vs 0.62 for the base; too small to separate
  the models).

## Links

- Model: https://huggingface.co/Rockerleo/partial-credit-qwen3-4b
- Training data: https://huggingface.co/datasets/Rockerleo/partial-credit-wice-sft
- Eval data: https://huggingface.co/datasets/Rockerleo/partial-credit-wice-eval
- Code: https://github.com/MohitGoyal09/halo, branch partial-credit
