"""Partial Credit on Modal. Follows human-docs/modal.md (Halo 1.3.1 images, Volume v2 'halo-runs').

One-time:  modal setup ; modal secret create huggingface-secret HF_TOKEN=hf_...
Entrypoints (run from repo root):
  modal run modal_app.py::smoke                                  # unchanged Qwen3-4B LoRA example, 20 steps
  modal run modal_app.py::sft --run sft-v1 [--smoke]             # configs/sft.yaml on data/sft_train.jsonl
  modal run modal_app.py::evaluate --system base                 # base model on all eval sets
  modal run modal_app.py::evaluate --system sft-v1 --adapter-run sft-v1
  modal run modal_app.py::merge --run sft-v1                     # -> /mnt/halo/merged/sft-v1 (needed for GRPO)
  modal run modal_app.py::sample --adapter-run sft-v1 --limit 1500   # -> results/samples_sft-v1.jsonl
  python -m partial_credit.make_grpo_data --prompts data/grpo_prompts.jsonl \
      --samples results/samples_sft-v1.jsonl --out data/grpo_offline.jsonl
  modal run modal_app.py::grpo --run grpo-v1 --base-run sft-v1
  modal run modal_app.py::evaluate --system grpo-v1 --base /mnt/halo/merged/sft-v1 --adapter-run grpo-v1
  modal run modal_app.py::push --run sft-v1 --repo <hf_user>/partial-credit-qwen3-4b
Untested scaffold: check each step against Halo docs on first run.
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
EVAL_SETS = ("claim_test", "subclaim_test", "fa_gold")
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
def train_remote(kind: str, run: str, dataset: str, base_model: str | None = None, smoke: bool = False) -> int:
    import yaml
    _dirs()
    cfg = yaml.safe_load(open(f"/root/pc/configs/{kind}.yaml"))
    cfg["dataset"] = [f"/root/pc/data/{dataset}"]
    cfg["output_dir"] = f"/mnt/halo/checkpoints/{run}"
    if base_model:
        cfg["model_name_or_path"] = base_model
    if smoke:
        cfg.update({"max_steps": 20, "eval_strategy": "no", "save_steps": 20})
    path = f"/mnt/halo/configs/{run}.yaml"
    yaml.safe_dump(cfg, open(path, "w"), sort_keys=False)
    script = {"sft": "scripts/training/sft.py", "grpo_offline": "scripts/training/grpo/offline.py"}[kind]
    rc = subprocess.run(["python", script, path], cwd="/workspace").returncode
    volume.commit()
    return rc


@app.function(image=halo_image, gpu=GPU, volumes=VOLS, secrets=SECRETS, timeout=3600)
def merge_remote(run: str, base_model: str = BASE) -> str:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    out = f"/mnt/halo/merged/{run}"
    model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, _adapter_dir(run)).merge_and_unload()
    model.save_pretrained(out, safe_serialization=True)
    AutoTokenizer.from_pretrained(base_model).save_pretrained(out)
    volume.commit()
    return out


@app.function(image=vllm_image, gpu=GPU, volumes=VOLS, secrets=SECRETS, timeout=4 * 3600)
def infer_remote(eval_file: str, base: str = BASE, adapter_run: str | None = None, n: int = 1,
                 temperature: float = 0.0, limit: int | None = None, shuffle_seed: int | None = None) -> list[dict]:
    import random
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    from partial_credit.task import prompt_messages

    rows = [json.loads(l) for l in open(f"/root/pc/data/{eval_file}")]
    if shuffle_seed is not None:
        random.Random(shuffle_seed).shuffle(rows)
    if limit:
        rows = rows[:limit]
    llm = LLM(model=base, enable_lora=adapter_run is not None, max_lora_rank=64,
              max_model_len=12288, seed=0, gpu_memory_utilization=0.9)
    sp = SamplingParams(n=n, temperature=temperature, max_tokens=256, seed=0)
    lora = LoRARequest("pc", 1, _adapter_dir(adapter_run)) if adapter_run else None
    outs = llm.chat([prompt_messages(r["claim"], r["sentences"]) for r in rows], sp, lora_request=lora)
    return [{"id": r["id"], "texts": [o.text for o in out.outputs]} for r, out in zip(rows, outs)]


@app.function(image=halo_image, volumes=VOLS, secrets=SECRETS, timeout=3600)
def push_remote(run: str, repo: str) -> str:
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(repo, exist_ok=True, private=True)
    api.upload_folder(folder_path=_adapter_dir(run), repo_id=repo)
    return f"https://huggingface.co/{repo} (private: flip to public on Sunday)"


# ---------------- local entrypoints ----------------

@app.local_entrypoint()
def smoke() -> None:
    rc = smoke_remote.remote()
    print("smoke rc", rc)
    if rc:
        raise SystemExit(rc)


@app.local_entrypoint()
def sft(run: str = "sft-v1", smoke: bool = False) -> None:
    rc = train_remote.remote("sft", run, "sft_train.jsonl", smoke=smoke)
    print("sft rc", rc)


@app.local_entrypoint()
def merge(run: str = "sft-v1") -> None:
    print(merge_remote.remote(run))


@app.local_entrypoint()
def grpo(run: str = "grpo-v1", base_run: str = "sft-v1", smoke: bool = False) -> None:
    rc = train_remote.remote("grpo_offline", run, "grpo_offline.jsonl",
                             base_model=f"/mnt/halo/merged/{base_run}", smoke=smoke)
    print("grpo rc", rc)


@app.local_entrypoint()
def sample(adapter_run: str = "sft-v1", k: int = 8, limit: int = 1500) -> None:
    rows = infer_remote.remote("grpo_prompts.jsonl", adapter_run=adapter_run, n=k, temperature=1.0,
                               limit=limit, shuffle_seed=0)
    Path("results").mkdir(exist_ok=True)
    out = Path(f"results/samples_{adapter_run}.jsonl")
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print("wrote", out, len(rows))


@app.local_entrypoint()
def evaluate(system: str, base: str = BASE, adapter_run: str = "", sets: str = ",".join(EVAL_SETS)) -> None:
    from partial_credit.metrics import score
    Path("results").mkdir(exist_ok=True)
    for s in sets.split(","):
        gold_path = Path(f"data/eval_{s}.jsonl")
        if not gold_path.exists():
            print("skip missing", gold_path); continue
        rows = infer_remote.remote(f"eval_{s}.jsonl", base=base, adapter_run=adapter_run or None)
        pred_path = Path(f"results/preds_{system}_{s}.jsonl")
        pred_path.write_text("".join(json.dumps({"id": r["id"], "text": r["texts"][0]}) + "\n" for r in rows))
        gold = [json.loads(l) for l in gold_path.open()]
        res = {"system": system, "set": s, **score(gold, {r["id"]: r["texts"][0] for r in rows})}
        with open("results/metrics.jsonl", "a") as f:
            f.write(json.dumps(res) + "\n")
        print(s, {k: res[k] for k in ("n", "accuracy", "false_assurance_rate", "macro_f1", "parse_fail_rate")})


@app.local_entrypoint()
def push(run: str = "sft-v1", repo: str = "") -> None:
    print(push_remote.remote(run, repo))
