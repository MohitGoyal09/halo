"""Partial Credit on Modal. Follows human-docs/modal.md (Halo 1.3.1 images, Volume v2 'halo-runs').

One-time:  modal setup ; modal secret create huggingface-secret HF_TOKEN=hf_...
Entrypoints (run from repo root). Checkpoints are chosen on claim dev; claim test and OOD are scored once (--final).
  modal run modal_app.py::sft --run sft-v1 [--smoke]             # configs/sft.yaml on data/sft_train.jsonl
  modal run modal_app.py::evaluate --system base --final         # base model, all sets, once
  modal run modal_app.py::evaluate --system sft-v1-ck60 --adapter-run sft-v1/checkpoint-60   # dev only
  modal run modal_app.py::merge --run sft-v1/checkpoint-60       # -> /mnt/halo/merged/sft-v1_checkpoint-60
  modal run modal_app.py::sample --base /mnt/halo/merged/sft-v1_checkpoint-60   # k=8 per GRPO prompt
  python -m partial_credit.make_grpo_data --prompts data/grpo_prompts.jsonl \
      --samples results/samples_sft-v1_checkpoint-60.jsonl --out data/grpo_offline.jsonl
  modal run modal_app.py::grpo --run grpo-v1 --base-run sft-v1_checkpoint-60
  modal run modal_app.py::merge --run grpo-v1 --base /mnt/halo/merged/sft-v1_checkpoint-60
  modal run modal_app.py::evaluate --system grpo-v1 --base /mnt/halo/merged/grpo-v1 [--final]  # the shipped model
  modal run modal_app.py::prompt_search                          # autoresearch: prompts on claim dev
  modal run modal_app.py::push --merged grpo-v1 --repo <hf_user>/partial-credit-qwen3-4b
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")  # keeps Modal's runtime off the image's packages
import modal  # noqa: E402

BASE = "Qwen/Qwen3-4B-Instruct-2507"
GPU = "H100"
EVAL_SETS = ("claim_dev", "claim_test", "fa_gold", "claim_test_claimonly", "claim_test_shuffled", "claim_test_cue",
             "fa_gold_claimonly", "fa_gold_shuffled", "fa_gold_cue")
ENV = {
    "PYTHONPATH": "/workspace:/root",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "HF_HOME": "/mnt/halo/hf",
    "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
    "TMPDIR": "/mnt/halo/tmp",
    "HALO_DATA_ROOT": "/mnt/halo",
}

app = modal.App("partial-credit")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
VOLS = {"/mnt/halo": volume}
SECRETS = [modal.Secret.from_name("huggingface-secret")]


def _with_project(img: modal.Image) -> modal.Image:
    return (img.add_local_python_source("partial_credit")
               .add_local_dir("configs", "/root/pc/configs")
               .add_local_dir("data", "/root/pc/data"))


halo_image = _with_project(
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.1").entrypoint([]).env(ENV))
# Keep the vLLM image's own PYTHONPATH (Halo's sitecustomize loads the vLLM patches).
vllm_image = _with_project(
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1").entrypoint([])
    .env({"VLLM_SERVER_DEV_MODE": "0", "HF_HOME": "/mnt/halo/hf"}))


def _dirs() -> None:
    for sub in ("hf", "hf/datasets", "tmp", "checkpoints", "merged", "configs"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)


def _adapter_dir(run: str) -> str:
    root = Path("/mnt/halo/checkpoints") / run
    if (root / "adapter_config.json").exists():
        return str(root)
    cks = sorted(root.glob("checkpoint-*/adapter_config.json"), key=lambda p: int(p.parent.name.split("-")[1]))
    if not cks:
        raise FileNotFoundError(f"no adapter under {root}")
    return str(cks[-1].parent)


# ---------------- remote functions ----------------

@app.function(image=halo_image, gpu=GPU, volumes=VOLS, secrets=SECRETS, timeout=2 * 3600)
def smoke_remote() -> int:
    _dirs()
    cmd = ["python", "scripts/training/sft.py", "examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml",
           "--max_steps=20", "--report_to=none", "--output_dir=/mnt/halo/checkpoints/smoke",
           "--eval_strategy=no", "--per_device_train_batch_size=1", "--gradient_accumulation_steps=16"]
    rc = subprocess.run(cmd, cwd="/workspace").returncode
    volume.commit()
    return rc


@app.function(image=halo_image, gpu=GPU, volumes=VOLS, secrets=SECRETS, timeout=8 * 3600)
def train_remote(kind: str, run: str, dataset: str, base_model: str | None = None, smoke: bool = False,
                 epochs: float | None = None, overrides: dict | None = None) -> int:
    import yaml
    _dirs()
    cfg = yaml.safe_load(open(f"/root/pc/configs/{kind}.yaml"))
    cfg["dataset"] = [f"/root/pc/data/{dataset}"]
    cfg["output_dir"] = f"/mnt/halo/checkpoints/{run}"
    if base_model:
        cfg["model_name_or_path"] = base_model
    if smoke:
        cfg.update({"max_steps": 20, "eval_strategy": "no", "save_steps": 20})
    if epochs:
        cfg["num_train_epochs"] = epochs
    cfg.update(overrides or {})
    path = f"/mnt/halo/configs/{run}.yaml"
    yaml.safe_dump(cfg, open(path, "w"), sort_keys=False)
    script = {"sft": "scripts/training/sft.py", "grpo_offline": "scripts/training/grpo/offline.py"}[kind]
    rc = subprocess.run(["python", script, path], cwd="/workspace").returncode
    volume.commit()
    return rc


@app.function(image=halo_image, cpu=8, memory=65536, volumes=VOLS, secrets=SECRETS, timeout=3600)
def merge_remote(run: str, base_model: str = BASE) -> str:
    """Merge the adapter of `run` into `base_model` (the model it was TRAINED on: Qwen for SFT, the merged SFT
    model for GRPO). Merged in fp32, saved in bf16, so a small GRPO delta is not rounded away in bf16 adds."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    adapter = _adapter_dir(run)
    trained_on = json.load(open(f"{adapter}/adapter_config.json")).get("base_model_name_or_path")
    if trained_on and trained_on != base_model:
        raise ValueError(f"adapter {adapter} was trained on {trained_on}, not {base_model}: pass --base")
    out = f"/mnt/halo/merged/{run.replace('/', '_')}"
    model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.float32)
    model = PeftModel.from_pretrained(model, adapter).merge_and_unload().to(torch.bfloat16)
    model.save_pretrained(out, safe_serialization=True)
    AutoTokenizer.from_pretrained(base_model).save_pretrained(out)
    volume.commit()
    return out


@app.function(image=vllm_image, gpu=GPU, volumes=VOLS, secrets=SECRETS, timeout=4 * 3600)
def infer_remote(eval_files: list[str], base: str = BASE, adapter_run: str | None = None, n: int = 1,
                 temperature: float = 0.0, limit: int | None = None, shuffle_seed: int | None = None,
                 system_prompt: str | None = None, structured: bool = False) -> dict[str, list[dict]]:
    """Completions for every row of each file, loading the model once. {file: [{"id", "texts"}]}."""
    import random
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    from partial_credit.task import prompt_messages

    llm = LLM(model=base, enable_lora=adapter_run is not None, max_lora_rank=64,
              max_model_len=12288, seed=0, gpu_memory_utilization=0.9)
    sp = SamplingParams(n=n, temperature=temperature, max_tokens=768 if structured else 256, seed=0)
    lora = LoRARequest("pc", 1, _adapter_dir(adapter_run)) if adapter_run else None
    out: dict[str, list[dict]] = {}
    for eval_file in eval_files:
        rows = [json.loads(l) for l in open(f"/root/pc/data/{eval_file}")]
        if shuffle_seed is not None:
            random.Random(shuffle_seed).shuffle(rows)
        if limit:
            rows = rows[:limit]
        msgs = [prompt_messages(r["claim"], r["sentences"], structured=structured) for r in rows]
        if system_prompt is not None:  # prompt search on claim dev only (autoresearch); never on test sets
            assert eval_file == "eval_claim_dev.jsonl", eval_file
            msgs = [[{"role": "system", "content": system_prompt}, m[1]] for m in msgs]
        res = llm.chat(msgs, sp, lora_request=lora)
        out[eval_file] = [{"id": r["id"], "texts": [o.text for o in o_.outputs]} for r, o_ in zip(rows, res)]
    return out


@app.function(image=halo_image, volumes=VOLS, secrets=SECRETS, timeout=3600)
def push_remote(merged: str, repo: str) -> str:
    """Upload a MERGED full model (weights + tokenizer), the thing judges load: an adapter trained on a merged
    SFT base points at a Volume path nobody else has."""
    from huggingface_hub import HfApi
    path = f"/mnt/halo/merged/{merged}"
    if not Path(path, "config.json").exists():
        raise FileNotFoundError(f"{path} is not a merged model: run merge first")
    api = HfApi()
    api.create_repo(repo, exist_ok=True, private=True)
    api.upload_folder(folder_path=path, repo_id=repo)
    return f"https://huggingface.co/{repo} (private: make it public for the final submission)"


# ---------------- local entrypoints ----------------

@app.local_entrypoint()
def smoke() -> None:
    rc = smoke_remote.remote()
    print("smoke rc", rc)
    if rc:
        raise SystemExit(rc)


@app.local_entrypoint()
def sft(run: str = "sft-v1", smoke: bool = False, epochs: float = 0.0, model: str = "",
        dataset: str = "sft_train.jsonl", seed: int = -1, assistant_marker: str = "") -> None:
    """--model swaps the base (e.g. Qwen/Qwen3-8B, same tokenizer family as the data budgets); --seed sets the
    training seed (config default 0); --assistant-marker sets the chat-template text before assistant content
    (needed for non-Qwen bases, e.g. Llama 3)."""
    ov = {"seed": seed} if seed >= 0 else {}
    if assistant_marker:
        ov["assistant_message_template"] = assistant_marker.encode().decode("unicode_escape")
    rc = train_remote.remote("sft", run, dataset, base_model=model or None, smoke=smoke,
                             epochs=epochs or None, overrides=ov or None)
    print("sft rc", rc)
    if rc:
        raise SystemExit(rc)


@app.local_entrypoint()
def merge(run: str = "sft-v1", base: str = BASE) -> None:
    """SFT: merge --run sft-v1/checkpoint-N. GRPO: merge --run grpo-v1 --base /mnt/halo/merged/<sft merged>."""
    print(merge_remote.remote(run, base))


@app.local_entrypoint()
def grpo(run: str = "grpo-v1", base_run: str = "sft-v1", smoke: bool = False,
         dataset: str = "grpo_offline.jsonl", max_completion: int = 0) -> None:
    rc = train_remote.remote("grpo_offline", run, dataset,
                             overrides={"max_completion_length": max_completion} if max_completion else None,
                             base_model=f"/mnt/halo/merged/{base_run}", smoke=smoke)
    print("grpo rc", rc)
    if rc:
        raise SystemExit(rc)


@app.local_entrypoint()
def sample(base: str = "/mnt/halo/merged/sft-v1", k: int = 8, limit: int = 1500, structured: bool = False) -> None:
    """k samples per GRPO prompt from the MERGED SFT model, the exact model offline GRPO then trains."""
    rows = infer_remote.remote(["grpo_prompts.jsonl"], base=base, n=k, temperature=1.0,
                               limit=limit, shuffle_seed=0, structured=structured)["grpo_prompts.jsonl"]
    Path("results").mkdir(parents=True, exist_ok=True)
    out = Path(f"results/samples_{Path(base).name}.jsonl")
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print("wrote", out, len(rows))


@app.local_entrypoint()
def evaluate(system: str, base: str = BASE, adapter_run: str = "", sets: str = "claim_dev", final: bool = False) -> None:
    """Default: claim dev only (checkpoint choice). --final adds claim test, OOD and ablations, once per system."""
    import datetime as dt
    from partial_credit.metrics import score
    Path("results").mkdir(exist_ok=True)
    wanted = list(EVAL_SETS) if final else sets.split(",")
    held_out = [s for s in wanted if s != "claim_dev"]
    if held_out and not final:
        raise SystemExit(f"{held_out} are held-out sets: pass --final (run once per system)")
    if final and Path("results/metrics.jsonl").exists() and any(
            r["system"] == system and r["set"] == "claim_test" for r in map(json.loads, open("results/metrics.jsonl"))):
        raise SystemExit(f"{system} already has a claim_test row: the test set is scored once per system")
    names = [s for s in wanted if Path(f"data/eval_{s}.jsonl").exists()]
    print("skip missing:", sorted(set(wanted) - set(names)))
    preds = infer_remote.remote([f"eval_{s}.jsonl" for s in names], base=base, adapter_run=adapter_run or None)
    when = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    for s in names:
        rows = preds[f"eval_{s}.jsonl"]
        gold_path = Path(f"data/eval_{s}.jsonl")
        pred_path = Path(f"results/preds_{system}_{s}.jsonl")
        pred_path.write_text("".join(json.dumps({"id": r["id"], "text": r["texts"][0]}) + "\n" for r in rows))
        gold = [json.loads(l) for l in gold_path.open()]
        res = {"system": system, "set": s, "base": base, "adapter_run": adapter_run or None, "decoding": "greedy",
               "date": when, **score(gold, {r["id"]: r["texts"][0] for r in rows})}
        with open("results/metrics.jsonl", "a") as f:
            f.write(json.dumps(res) + "\n")
        print(s, {k: res[k] for k in ("n", "accuracy", "false_assurance_rate", "macro_f1", "parse_fail_rate")})


@app.function(image=vllm_image, gpu=GPU, volumes=VOLS, secrets=SECRETS, timeout=3 * 3600)
def select_remote(adapters: list[str], base: str = BASE, structured: bool = False) -> dict[str, list[dict]]:
    """Greedy claim-dev answers for several LoRA checkpoints, loading the base model once. Dev only."""
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    from partial_credit.task import prompt_messages

    rows = [json.loads(l) for l in open("/root/pc/data/eval_claim_dev.jsonl")]
    llm = LLM(model=base, enable_lora=True, max_lora_rank=64, max_loras=1, max_model_len=12288, seed=0,
              gpu_memory_utilization=0.9)
    sp = SamplingParams(temperature=0.0, max_tokens=768 if structured else 256, seed=0)
    msgs = [prompt_messages(r["claim"], r["sentences"], structured=structured) for r in rows]
    out = {}
    for i, ad in enumerate(adapters, start=1):
        res = llm.chat(msgs, sp, lora_request=LoRARequest(ad, i, _adapter_dir(ad)))
        out[ad] = [{"id": r["id"], "text": o.outputs[0].text} for r, o in zip(rows, res)]
    return out


@app.local_entrypoint()
def select(run: str = "sft-v1", steps: str = "20,40,60,80,87", base: str = BASE, structured: bool = False) -> None:
    """Score each checkpoint of `run` on claim dev; append one metrics row each (system <run>-ck<step>)."""
    import datetime as dt
    from partial_credit.metrics import score
    ads = [f"{run}/checkpoint-{s}" for s in steps.split(",")]
    preds = select_remote.remote(ads, base, structured)
    gold = [json.loads(l) for l in open("data/eval_claim_dev.jsonl")]
    when = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    with open("results/metrics.jsonl", "a") as f:
        for ad, rows in preds.items():
            name = f"{run}-ck{ad.rsplit('-', 1)[1]}"
            Path(f"results/preds_{name}_claim_dev.jsonl").write_text(
                "".join(json.dumps({"id": r["id"], "text": r["text"]}) + "\n" for r in rows))
            res = {"system": name, "set": "claim_dev", "base": base, "adapter_run": ad, "decoding": "greedy",
                   "date": when, **score(gold, {r["id"]: r["text"] for r in rows})}
            f.write(json.dumps(res) + "\n")
            print(f"{name:16} macroF1 {res['macro_f1']:.3f}  acc {res['accuracy']:.3f}  FA {res['false_assurance_rate']:.3f}"
                  f"  Srec {res['supported_recall']:.3f}  reward {res['mean_reward']:+.3f}  parsefail {res['parse_fail_rate']:.3f}")


@app.function(image=vllm_image, gpu=GPU, volumes=VOLS, secrets=SECRETS, timeout=2 * 3600)
def label_probs_remote(eval_file: str, base: str = BASE) -> list[dict]:
    """P(label) per row: the model's probability of each forced answer prefix {"label": "<L>". One prefill per
    label, no sampling. Feeds the decision-threshold curve (FA vs supported recall)."""
    import math
    from vllm import LLM, SamplingParams
    from partial_credit.task import LABELS, prompt_messages

    rows = [json.loads(l) for l in open(f"/root/pc/data/{eval_file}")]
    llm = LLM(model=base, max_model_len=12288, seed=0, gpu_memory_utilization=0.9)
    tok = llm.get_tokenizer()
    sp = SamplingParams(max_tokens=1, prompt_logprobs=0)
    prompts, spans = [], []
    for r in rows:
        head = tok.apply_chat_template(prompt_messages(r["claim"], r["sentences"]), tokenize=False,
                                       add_generation_prompt=True)
        n_head = len(tok(head, add_special_tokens=False).input_ids)
        for lab in LABELS:
            prompts.append(head + '{"label": "' + lab + '"')
            spans.append(n_head)
    outs = llm.generate(prompts, sp)
    res = []
    for k, r in enumerate(rows):
        lps = []
        for j in range(len(LABELS)):
            o = outs[3 * k + j]
            plp = o.prompt_logprobs
            ids = o.prompt_token_ids
            lps.append(sum(plp[t][ids[t]].logprob for t in range(spans[3 * k + j], len(ids))))
        m = max(lps)
        z = sum(math.exp(x - m) for x in lps)
        res.append({"id": r["id"], "probs": {lab: math.exp(x - m) / z for lab, x in zip(LABELS, lps)}})
    return res


@app.local_entrypoint()
def label_probs(base: str, name: str, sets: str = "claim_dev", final: bool = False) -> None:
    """Writes results/probs_<name>_<set>.jsonl. Held-out sets only with --final, for a model already chosen on dev."""
    held_out = [s for s in sets.split(",") if s != "claim_dev"]
    if held_out and not final:
        raise SystemExit(f"{held_out} are held-out sets: pass --final")
    for s in sets.split(","):
        rows = label_probs_remote.remote(f"eval_{s}.jsonl", base)
        Path(f"results/probs_{name}_{s}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        print("wrote", s, len(rows))


MINICHECK_REV = "1ed7786bcda3fa1dc35f7c4ed9e3f36b785d33b8"  # pinned: the repo runs remote code
MINICHECK = "bespokelabs/Bespoke-MiniCheck-7B"  # strongest small open fact-checker (binary); CC BY-NC 4.0, research use
MINICHECK_PROMPT = ("Determine whether the provided claim is consistent with the corresponding document. Consistency "
                    "in this context implies that all information presented in the claim is substantiated by the "
                    "document. If not, it should be considered inconsistent.\nDocument: {doc}\nClaim: {claim}\n"
                    "Please assess the claim's consistency with the document by responding with either \"yes\" or "
                    "\"no\".\nAnswer:")


@app.function(image=vllm_image, gpu=GPU, volumes=VOLS, secrets=SECRETS, timeout=2 * 3600)
def minicheck_remote(eval_files: list[str]) -> dict[str, list[dict]]:
    """Bespoke-MiniCheck-7B, yes/no per claim and page. Binary: yes -> supported, no -> not fully supported."""
    from vllm import LLM, SamplingParams
    llm = LLM(model=MINICHECK, revision=MINICHECK_REV, max_model_len=16384, seed=0, gpu_memory_utilization=0.9, trust_remote_code=True)
    sp = SamplingParams(temperature=0.0, max_tokens=2, seed=0)
    out = {}
    for f in eval_files:
        rows = [json.loads(l) for l in open(f"/root/pc/data/{f}")]
        msgs = [[{"role": "user", "content": MINICHECK_PROMPT.format(doc="\n".join(r["sentences"]), claim=r["claim"])}]
                for r in rows]
        res = llm.chat(msgs, sp)
        out[f] = [{"id": r["id"], "text": o.outputs[0].text} for r, o in zip(rows, res)]
    return out


@app.local_entrypoint()
def minicheck(sets: str = "claim_dev,claim_test,fa_gold") -> None:
    """Baseline rows system=minicheck-7b. Answers map to {"label": supported | not_supported}: binary, so only
    false_assurance_rate and supported_recall are comparable; its macro-F1 is not a 3-class score."""
    import datetime as dt
    from partial_credit.metrics import score
    from partial_credit.task import render_answer
    names = sets.split(",")
    preds = minicheck_remote.remote([f"eval_{s}.jsonl" for s in names])
    when = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    with open("results/metrics.jsonl", "a") as fh:
        for s in names:
            rows = preds[f"eval_{s}.jsonl"]
            mapped = {r["id"]: render_answer("supported" if r["text"].strip().lower().startswith("yes")
                                             else "not_supported", []) for r in rows}
            Path(f"results/preds_minicheck-7b_{s}.jsonl").write_text(
                "".join(json.dumps({"id": r["id"], "text": r["text"]}) + "\n" for r in rows))
            gold = [json.loads(l) for l in open(f"data/eval_{s}.jsonl")]
            res = {"system": "minicheck-7b", "set": s, "base": MINICHECK, "binary": True, "date": when,
                   **score(gold, mapped)}
            fh.write(json.dumps(res) + "\n")
            print(s, {k: res[k] for k in ("n", "false_assurance_rate", "supported_recall", "accuracy")})


@app.function(image=vllm_image, gpu=GPU, volumes=VOLS, secrets=SECRETS, timeout=2 * 3600)
def prompt_search_remote(prompts: list[str], limit: int | None = None) -> list[list[dict]]:
    """Base model on claim dev under each candidate system prompt; loads the model once. Dev only."""
    from vllm import LLM, SamplingParams
    from partial_credit.task import render_user

    rows = [json.loads(l) for l in open("/root/pc/data/eval_claim_dev.jsonl")][:limit]
    llm = LLM(model=BASE, max_model_len=12288, seed=0, gpu_memory_utilization=0.9)
    sp = SamplingParams(temperature=0.0, max_tokens=256, seed=0)
    out = []
    for system in prompts:
        msgs = [[{"role": "system", "content": system},
                 {"role": "user", "content": render_user(r["claim"], r["sentences"])}] for r in rows]
        out.append([{"id": r["id"], "text": o.outputs[0].text} for r, o in zip(rows, llm.chat(msgs, sp))])
    return out


@app.local_entrypoint()
def prompt_search(candidates: str = ".autoresearch/pc/candidates.json", limit: int = 0) -> None:
    """Score candidate system prompts on claim dev (autoresearch). Writes .autoresearch/pc/outputs.json."""
    prompts = json.load(open(candidates))
    res = prompt_search_remote.remote([c["text"] for c in prompts], limit or None)
    Path(candidates).with_name("outputs.json").write_text(json.dumps(
        [{"name": c["name"], "preds": r} for c, r in zip(prompts, res)]))
    print("scored", len(prompts), "prompts")


@app.local_entrypoint()
def diagnose(base: str, name: str, sets: str = "subclaim_dev,claim_dev_oracle") -> None:
    """Diagnostic runs on DEV-derived sets only (oracle subclaims, oracle evidence). Writes results/preds_<name>_<set>."""
    names = sets.split(",")
    assert all("dev" in s and "test" not in s for s in names), names
    preds = infer_remote.remote([f"eval_{s}.jsonl" for s in names], base=base)
    for s in names:
        Path(f"results/preds_{name}_{s}.jsonl").write_text(
            "".join(json.dumps({"id": r["id"], "text": r["texts"][0]}) + "\n" for r in preds[f"eval_{s}.jsonl"]))
        print("wrote", s, len(preds[f"eval_{s}.jsonl"]))


@app.function(image=halo_image, gpu=GPU, volumes=VOLS, secrets=SECRETS, timeout=3 * 3600)
def eval_hf_remote(model: str, split: str = "claim_test") -> str:
    """The judge-runnable eval (partial_credit/eval_hf.py) inside Halo's training image: transformers, no vLLM."""
    r = subprocess.run(["python", "-m", "partial_credit.eval_hf", "--model", model, "--split", split,
                        "--out", "/tmp/pc_eval"], cwd="/root", capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr[-3000:])
    return r.stdout.strip().splitlines()[-1]


@app.local_entrypoint()
def eval_hf(models: str = "Qwen/Qwen3-4B-Instruct-2507,Rockerleo/partial-credit-qwen3-4b", split: str = "claim_test") -> None:
    """Verify the judge-runnable eval in the training image; appends results/eval_hf.jsonl."""
    for line in eval_hf_remote.map(models.split(","), kwargs={"split": split}):
        with open("results/eval_hf.jsonl", "a") as f:
            f.write(line + "\n")
        print(line[:400])


@app.local_entrypoint()
def vote(base: str, name: str, k: int = 5, temperature: float = 0.7) -> None:
    """C3 self-consistency on claim dev: k samples, majority label (ties -> greedy answer). Dev only."""
    import datetime as dt
    from collections import Counter
    from partial_credit.metrics import score
    from partial_credit.task import parse_answer
    out = infer_remote.remote(["eval_claim_dev.jsonl"], base=base, n=k, temperature=temperature)["eval_claim_dev.jsonl"]
    greedy = {r["id"]: r["texts"][0] for r in infer_remote.remote(["eval_claim_dev.jsonl"], base=base)["eval_claim_dev.jsonl"]}
    gold = {g["id"]: g for g in map(json.loads, open("data/eval_claim_dev.jsonl"))}
    chosen = {}
    for r in out:
        n = len(gold[r["id"]]["sentences"])
        parsed = [parse_answer(t, n) for t in r["texts"]]
        votes = Counter(p["label"] for p in parsed if p)
        top = votes.most_common()
        g = parse_answer(greedy[r["id"]], n)
        if not top or (len(top) > 1 and top[0][1] == top[1][1]):
            chosen[r["id"]] = greedy[r["id"]]
        elif g and g["label"] == top[0][0]:
            chosen[r["id"]] = greedy[r["id"]]
        else:  # the first sample carrying the majority label (keeps its evidence)
            chosen[r["id"]] = next(t for t, p in zip(r["texts"], parsed) if p and p["label"] == top[0][0])
    res = {"system": name, "set": "claim_dev", "base": base, "decoding": f"vote{k}@T{temperature}",
           "date": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
           **score(list(gold.values()), chosen)}
    with open("results/metrics.jsonl", "a") as f:
        f.write(json.dumps(res) + "\n")
    print(name, {k_: res[k_] for k_ in ("macro_f1", "accuracy", "false_assurance_rate", "supported_recall")})


E7_MERGED = ["sft-c6_checkpoint-140:s", "sft-v2_checkpoint-140", "grpo-c8_checkpoint-1000:s", "sft-c9_checkpoint-140",
             "sft-c10_checkpoint-160:s", "sft-8b_checkpoint-174", "grpo-v2_checkpoint-800"]  # order = eval_ensemble.MEMBERS


@app.function(image=halo_image, gpu=GPU, volumes=VOLS, secrets=SECRETS, timeout=3600)
def eval_base_via_ensemble_remote(split: str = "claim_test") -> str:
    """The base model through the same judge command: one member, plain vote (--supported-votes 0)."""
    r = subprocess.run(["python", "-m", "partial_credit.eval_ensemble", "--split", split, "--members",
                        "Qwen/Qwen3-4B-Instruct-2507", "--supported-votes", "0", "--out", "/tmp/pc_eval"],
                       cwd="/root", capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr[-3000:])
    return r.stdout.strip().splitlines()[-1]


@app.local_entrypoint()
def eval_base_via_ensemble() -> None:
    line = eval_base_via_ensemble_remote.remote()
    with open("results/eval_ensemble.jsonl", "a") as f:
        f.write(line + "\n")
    print(line[:600])


@app.function(image=halo_image, gpu=GPU, volumes=VOLS, secrets=SECRETS, timeout=6 * 3600)
def eval_ensemble_remote(split: str = "claim_test") -> str:
    """E7 with the judge-runnable script, members read from the merged weights on the Volume."""
    members = ",".join("/mnt/halo/merged/" + m for m in E7_MERGED)
    r = subprocess.run(["python", "-m", "partial_credit.eval_ensemble", "--split", split, "--members", members,
                        "--out", "/tmp/pc_eval"], cwd="/root", capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr[-3000:])
    line = r.stdout.strip().splitlines()[-1]
    Path("/mnt/halo/results").mkdir(parents=True, exist_ok=True)  # survives a dropped local client
    import time as _t
    tag = _t.strftime("%Y%m%d-%H%M%S")  # one folder per run: repeats keep their own member predictions
    d = Path("/mnt/halo/results", f"E7_{split}_{tag}")
    d.mkdir(parents=True, exist_ok=True)
    (d / "metrics.json").write_text(line)
    for f in Path("/tmp/pc_eval").glob("preds_*"):
        (d / f.name).write_text(f.read_text())
    volume.commit()
    return line


@app.local_entrypoint()
def eval_ensemble(split: str = "claim_test") -> None:
    line = eval_ensemble_remote.remote(split)
    with open("results/eval_ensemble.jsonl", "a") as f:
        f.write(line + "\n")
    print(line[:1500])


@app.local_entrypoint()
def push(merged: str = "", repo: str = "") -> None:
    print(push_remote.remote(merged, repo))


# ---------------- paper-stage experiments (branch paper; not part of the submission) ----------------

@app.local_entrypoint()
def members_infer(sets: str = "eval_fa_gold.jsonl", tag: str = "paper") -> None:
    """Greedy answers of every E7 member on the given files (vLLM, one H100 per member, in parallel).
    Writes results/<tag>/preds_<member>_<set>.jsonl in the eval_ensemble format ({"id", "text"})."""
    files = sets.split(",")
    calls = [infer_remote.spawn(files, base="/mnt/halo/merged/" + m.split(":")[0], structured=m.endswith(":s"))
             for m in E7_MERGED]
    out = Path("results") / tag
    out.mkdir(parents=True, exist_ok=True)
    for m, c in zip(E7_MERGED, calls):
        res = c.get()
        for f, rows in res.items():
            name = f.removeprefix("eval_").removesuffix(".jsonl")
            (out / f"preds_{m.split(':')[0].replace('/', '__')}_{name}.jsonl").write_text(
                "".join(json.dumps({"id": r["id"], "text": r["texts"][0]}) + "\n" for r in rows))
        print("done", m)


@app.local_entrypoint()
def merged_infer(models: str, sets: str = "eval_claim_test.jsonl", tag: str = "paper") -> None:
    """Greedy answers of named merged models (comma list, ':s' = structured) on the given files, one H100 each."""
    ms = models.split(",")
    base = lambda m: m.split(":")[0].removeprefix("hf=") if m.startswith("hf=") else "/mnt/halo/merged/" + m.split(":")[0]  # noqa: E731
    calls = [infer_remote.spawn(sets.split(","), base=base(m), structured=m.endswith(":s")) for m in ms]
    out = Path("results") / tag
    out.mkdir(parents=True, exist_ok=True)
    for m, c in zip(ms, calls):
        for f, rows in c.get().items():
            name = f.removeprefix("eval_").removesuffix(".jsonl")
            (out / f"preds_{m.split(':')[0].replace('/', '__')}_{name}.jsonl").write_text(
                "".join(json.dumps({"id": r["id"], "text": r["texts"][0]}) + "\n" for r in rows))
        print("done", m)



@app.local_entrypoint()
def adapter_infer(jobs: str, tag: str = "crossfit") -> None:
    """jobs: comma list of run/checkpoint-N@file[:s] (Qwen3-4B base + LoRA, vLLM); one H100 each, in parallel."""
    js = jobs.split(",")
    calls = []
    for j in js:
        run, f = j.split("@")
        calls.append(infer_remote.spawn([f.removesuffix(":s")], adapter_run=run, structured=f.endswith(":s")))
    out = Path("results") / tag
    out.mkdir(parents=True, exist_ok=True)
    for j, c in zip(js, calls):
        run, f = j.split("@")
        for fn, rows in c.get().items():
            name = fn.removeprefix("eval_").removesuffix(".jsonl")
            (out / f"preds_{run.split('/')[0]}_{name}.jsonl").write_text(
                "".join(json.dumps({"id": r["id"], "text": r["texts"][0]}) + "\n" for r in rows))
        print("done", j)
