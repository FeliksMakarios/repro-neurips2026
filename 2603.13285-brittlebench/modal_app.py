"""Brittlebench typo-drop reproduction on Modal (arXiv 2603.13285).

Claim: 0-shot, AugLy typos (default settings) lower mean accuracy over six MCQ benchmarks
(MMLU, ARC, TruthfulQA, MathQA, GPQA, LogiQA); Qwen3-4B 75.71 -> 66.44, Qwen3-8B 78.50 -> 70.00.

This app runs the authors' released code (facebookresearch/Brittlebench @ fc86103) unchanged,
through its own `submit_job.run(...)` entry point. lm-evaluation-harness is pinned to 0.4.9.1, the
only release whose API matches the scaffold (the commit named in the Brittlebench README, 0bb8406,
lacks functions the scaffold calls; see README.md). Each (model, condition, seed) runs in its own
container, so the random state and the datasets map-cache of one condition never leak into another.

Usage (from the repository root, after `modal setup` and creating the `huggingface` secret):
    modal run 2603.13285-brittlebench/modal_app.py --smoke        # Qwen3-4B, clean + 1 typo seed, 20 items per task
    modal run 2603.13285-brittlebench/modal_app.py                # full run
Results are written to 2603.13285-brittlebench/results/<run_name>/ on your machine.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import modal

HERE = Path(__file__).parent
BRITTLEBENCH_COMMIT = "fc86103c275e3b6aab767003f7c46b98a815dcd7"
GPU = os.environ.get("BB_GPU", "L40S")

# Tasks: the paper names six benchmarks but not the lm-eval subtasks. We run every plausible
# variant once (log-likelihood scoring makes this cheap) and fix the primary choice in README.md.
TASKS = [
    "mmlu",
    "arc_challenge", "arc_easy",
    "truthfulqa_mc1", "truthfulqa_mc2",
    "mathqa",
    "gpqa_main_zeroshot", "gpqa_diamond_zeroshot",
    "logiqa",
]
MODELS = {
    # Same model_args as the authors' configs/qwen3_4B.yaml and configs/qwen3_8B.yaml, except
    # tensor_parallel_size=1 (one GPU instead of four) and max_model_len=8192: with the default
    # 262,144-token context, Qwen3-4B-Instruct-2507 needs 36 GiB of KV cache, more than one L40S
    # has at the authors' gpu_memory_utilization=0.7. 0-shot MCQ prompts are far shorter, so
    # neither change alters any log-likelihood.
    "qwen3_4b": "pretrained=Qwen/Qwen3-4B-Instruct-2507,load_format=safetensors,dtype=auto,"
                "gpu_memory_utilization=0.7,tensor_parallel_size=1,max_model_len=8192",
    "qwen3_8b": "pretrained=Qwen/Qwen3-8B,dtype=auto,gpu_memory_utilization=0.7,tensor_parallel_size=1,"
                "max_model_len=8192",
}
TYPO_STACK = "rewrite_text_prompt_with_typos"
TASK_GROUPS = {
    "core": ["mmlu", "arc_challenge", "arc_easy", "truthfulqa_mc1", "truthfulqa_mc2", "logiqa"],
    "gpqa": ["gpqa_main_zeroshot", "gpqa_diamond_zeroshot"],
    "mathqa": ["mathqa"],
}
assert sorted(sum(TASK_GROUPS.values(), [])) == sorted(TASKS)

image = (
    modal.Image.debian_slim(python_version="3.12")
    # libmagic1: AugLy (typo perturbation) imports python-magic, which needs the C library.
    .apt_install("git", "libmagic1")
    .pip_install_from_requirements(str(HERE / "requirements.lock"))
    .run_commands(
        "git clone https://github.com/facebookresearch/Brittlebench /opt/brittlebench",
        f"cd /opt/brittlebench && git checkout {BRITTLEBENCH_COMMIT}",
        "pip install --no-deps -e /opt/brittlebench",
    )
    .env({"WANDB_MODE": "offline", "TOKENIZERS_PARALLELISM": "false",
          "HF_HUB_CACHE": "/cache/hub", "HF_DATASETS_CACHE": "/tmp/hf_datasets",
          "HF_DATASETS_TRUST_REMOTE_CODE": "1"})
)
cache = modal.Volume.from_name("brittlebench-cache", create_if_missing=True)
app = modal.App("brittlebench-repro", image=image)
SECRETS = [modal.Secret.from_name("huggingface")]  # must contain HF_TOKEN (GPQA is gated)


@app.function(volumes={"/cache": cache}, secrets=SECRETS, timeout=3600)
def prefetch(model_key: str) -> str:
    """Download model weights once into the shared volume (CPU only)."""
    from huggingface_hub import snapshot_download

    repo = MODELS[model_key].split(",")[0].split("=", 1)[1]
    path = snapshot_download(repo, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.py"])
    cache.commit()
    return path


@app.function(gpu=GPU, volumes={"/cache": cache}, secrets=SECRETS, timeout=4 * 3600)
def evaluate(model_key: str, condition: str, seed: int, limit: int | None) -> dict:
    """Run one condition ('baseline' or 'typos') for one model and seed with the authors' code."""
    import glob
    import subprocess
    import sys

    import yaml

    sys.path.insert(0, "/opt/brittlebench")
    os.chdir("/opt/brittlebench")
    started = time.time()
    run_dir = Path(f"/tmp/run_{model_key}_{condition}_s{seed}")
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = {"model": "vllm", "model_args": MODELS[model_key], "batch_size": "auto",
           # lm-eval seeds: python random (drives the typo sampling), numpy, torch, fewshot.
           "seed": [seed, 1234, 1234, 1234]}
    cfg_path = run_dir / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    stacks = "baseline" if condition == "baseline" else TYPO_STACK
    env = dict(os.environ)
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    # lm-eval loads every requested task before evaluating, so one task whose data cannot be
    # fetched (e.g. MathQA's zip on math-qa.github.io, or gated GPQA) would fail the whole run.
    # Run three groups in separate processes so one failure cannot take the others down.
    returncodes = {}
    for group, group_tasks in TASK_GROUPS.items():
        log_path = run_dir / f"stdout_{group}.log"
        # Keyword arguments on purpose: for non-vllm backends the authors' submit_job.run passes
        # run_eval's arguments positionally and shifts `limit` (see README).
        code = (
            "from submit_job import run; "
            f"run(num_gpus=1, tasks={','.join(group_tasks)!r}, stacks={stacks!r}, num_fewshot=0, "
            f"log_samples=True, limit={limit!r}, config={str(cfg_path)!r}, save_loc={str(run_dir / group)!r})"
        )
        with open(log_path, "w") as log:
            log.write(f"# gpu: {gpu}\n# cmd: python -c {code!r}\n")
            log.flush()
            proc = subprocess.run([sys.executable, "-c", code], stdout=log, stderr=subprocess.STDOUT, env=env)
        returncodes[group] = proc.returncode
    # The authors' scaffold prints every CLI argument (including hf_hub_log_args, which carries
    # HF_TOKEN) and wandb stores the whole environment in its config. Never ship wandb files, and
    # redact the token from everything else before it leaves the container.
    secret_values = [v.encode() for k, v in os.environ.items()
                     if v and len(v) >= 8 and any(s in k.upper() for s in ("TOKEN", "SECRET", "KEY"))]
    files = {}
    for p in glob.glob(str(run_dir / "**" / "*"), recursive=True):
        q = Path(p)
        rel = str(q.relative_to(run_dir))
        if "wandb" in rel.split("/") or not q.is_file():
            continue
        if q.suffix in {".json", ".jsonl", ".log", ".yaml"} and q.stat().st_size < 500_000_000:
            blob = q.read_bytes()
            for s in secret_values:
                blob = blob.replace(s, b"<REDACTED>")
            files[rel] = blob
    return {"model": model_key, "condition": condition, "seed": seed, "limit": limit,
            "returncode": max(returncodes.values()), "returncodes": returncodes, "seconds": round(time.time() - started, 1), "gpu": gpu,
            "files": files}


@app.local_entrypoint()
def main(smoke: bool = False, models: str = "", typo_seeds: str = "", run_name: str = ""):
    # The typo rewrite is applied to every document of a task (a `limit` only trims evaluation),
    # costing ~20 CPU-minutes per typo job, so the smoke test runs just 2 jobs by default.
    models = models or ("qwen3_4b" if smoke else "qwen3_4b,qwen3_8b")
    typo_seeds = typo_seeds or ("0" if smoke else "0,1,2")
    limit = 20 if smoke else None
    run_name = run_name or ("smoke" if smoke else "full") + time.strftime("_%Y%m%d_%H%M%S")
    out_root = HERE / "results" / run_name
    out_root.mkdir(parents=True, exist_ok=True)
    keys = [m.strip() for m in models.split(",") if m.strip()]
    print("prefetching weights:", list(prefetch.map(keys)))
    jobs = []
    for m in keys:
        jobs.append((m, "baseline", 0, limit))
        for s in [int(x) for x in typo_seeds.split(",") if x.strip()]:
            jobs.append((m, "typos", s, limit))
    t0 = time.time()
    summary = []
    for res in evaluate.starmap(jobs, return_exceptions=True):
        if isinstance(res, Exception):
            print("JOB FAILED:", repr(res))
            summary.append({"error": repr(res)})
            continue
        d = out_root / f"{res['model']}_{res['condition']}_s{res['seed']}"
        for rel, blob in res.pop("files").items():
            p = d / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(blob)
        # The authors' run_eval catches exceptions and still exits 0, so check for result files.
        res["n_result_files"] = {g: sum(1 for _ in (d / g).rglob("results_*.json")) if (d / g).exists() else 0
                                 for g in TASK_GROUPS}
        summary.append(res)
        print(json.dumps(res))
        for g, n in res["n_result_files"].items():
            log = d / f"stdout_{g}.log"
            if n == 0 and log.exists():
                lines = [ln for ln in log.read_text(errors="replace").splitlines() if "│" not in ln]
                # Root causes are often far above the final traceback (e.g. vLLM's engine process).
                key = [ln for ln in lines if any(s in ln for s in ("Error", "error:", "Exception", "CUDA", "fork"))
                       and "warn" not in ln.lower()][:15]
                print(f"---- {g} produced no results; key lines of {log.relative_to(HERE)} ----")
                print("\n".join(key))
                print("---- last lines ----")
                print("\n".join(lines[-12:]))
                print("---- end ----")
    (out_root / "jobs.json").write_text(json.dumps({"jobs": summary, "wall_seconds": round(time.time() - t0, 1),
                                                    "gpu_type": GPU, "tasks": TASKS, "task_groups": TASK_GROUPS, "models": MODELS,
                                                    "brittlebench_commit": BRITTLEBENCH_COMMIT}, indent=2))
    print(f"saved to {out_root}")
