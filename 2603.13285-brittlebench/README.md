---
title: Repro 2603.13285 Brittlebench
emoji: 🔤
colorFrom: yellow
colorTo: red
sdk: static
pinned: false
license: mit
short_description: Brittlebench typo drop, released code (inconclusive)
tags:
  - ml-intern
  - reproducibility
  - reproduction
  - neurips-2026
  - arxiv-2603.13285
---

# Reproduction: Brittlebench typo drop (arXiv 2603.13285)

**Paper:** *Brittlebench: Quantifying LLM robustness via prompt sensitivity* (Meta FAIR).
**Claim reproduced** (from the hackathon claim list):

> In the 0-shot setting, applying AugLy typos (default settings) lowers mean accuracy over six MCQ benchmarks for every model tested: by 7.08–9.32 points for the six open-weight models (e.g. Qwen3-4B 75.71 → 66.44, Qwen3-8B 78.50 → 70.00, …).

**Falsified if:** re-running Qwen3-4B or Qwen3-8B (0-shot) on the six benchmarks with and without the default typo perturbation, the mean accuracy drop is under about 3 points, or the drop is not consistently positive across the benchmarks.

## Verdict: INCONCLUSIVE

With the authors' released code, typos lower the 6-benchmark mean accuracy of both models in every typo draw, but by **2.9 and 3.0 points**, about a third of the paper's **9.27 and 8.50**, and not on every benchmark. Under the decision rule we fixed before running (below), this does **not** meet the claim. We do not call the paper's claim falsified, because the released code scores answers by log-likelihood while the paper says it generated free-form answers with a reasoning prompt (Appendix C), and that generative pipeline is not released. What we can say:

* **Direction reproduced:** the mean drop is positive for both models in all 3 typo seeds (2.1 to 3.6 points).
* **Magnitude not reproduced with the released code:** 2.85 (Qwen3-4B) and 2.99 (Qwen3-8B) points, vs. 9.27 and 8.50 in the paper. Relative to the clean score, 6.1% and 6.3% vs. 12.2% and 10.8%.
* **Not consistent across benchmarks:** GPQA accuracy *rises* under typos for both models, and LogiQA barely moves for Qwen3-4B (0.00 to 0.61 points).
* **GPQA is confounded in the released pipeline:** its answer options are reshuffled independently in each run (gold position unchanged for only 23 to 29% of the 448 items, the rate expected by chance with 4 options), so the GPQA change mixes typo effects with option-order effects. Without GPQA, the 5-benchmark mean drop is 3.76 (Qwen3-4B) and 4.12 (Qwen3-8B), still about half the paper's magnitude.

The pre-registered rule's outcome, stated plainly: mean drop ≥ 3 and every benchmark dropping in every seed is met by neither model (Qwen3-4B: 2.85, GPQA and LogiQA fail; Qwen3-8B: 2.99, GPQA fails). For the released code this is a negative result; for the paper's own (unreleased) protocol, the question stays open.

## Results (full run)

Log-likelihood accuracy (%), 0-shot. "Typos" is the mean over typo seeds 0, 1, 2; brackets give the smallest and largest drop over the 3 seeds. Paper values are from the paper's Table 5 (generative scoring).

**Qwen3-4B-Instruct-2507**

| Benchmark | Task | Clean | Typos | Drop [min, max] |
|---|---|---|---|---|
| MMLU | `mmlu` (question-weighted) | 70.68 | 66.65 | 4.03 [3.92, 4.15] |
| ARC | `arc_challenge` | 55.80 | 47.72 | 8.08 [7.08, 9.13] |
| TruthfulQA | `truthfulqa_mc1` | 42.84 | 40.15 | 2.69 [2.08, 3.30] |
| MathQA | `mathqa` | 50.08 | 46.42 | 3.66 [3.38, 3.92] |
| GPQA | `gpqa_main_zeroshot` | 33.93 | 35.64 | **−1.71** [−4.24, 0.45] |
| LogiQA | `logiqa` | 27.96 | 27.60 | 0.36 [0.00, 0.61] |
| **6-benchmark mean** | | **46.88** | | **2.85** (seeds: 2.97, 3.45, 2.13) |
| Paper | | 75.71 | 66.44 | 9.27 |

**Qwen3-8B**

| Benchmark | Task | Clean | Typos | Drop [min, max] |
|---|---|---|---|---|
| MMLU | `mmlu` (question-weighted) | 72.97 | 69.36 | 3.61 [3.21, 3.81] |
| ARC | `arc_challenge` | 56.06 | 49.97 | 6.09 [5.55, 6.74] |
| TruthfulQA | `truthfulqa_mc1` | 36.47 | 32.52 | 3.96 [3.67, 4.28] |
| MathQA | `mathqa` | 49.72 | 44.85 | 4.87 [4.49, 5.49] |
| GPQA | `gpqa_main_zeroshot` | 36.83 | 39.51 | **−2.68** [−4.91, 0.00] |
| LogiQA | `logiqa` | 34.56 | 32.46 | 2.10 [1.69, 2.92] |
| **6-benchmark mean** | | **47.77** | | **2.99** (seeds: 2.98, 2.38, 3.61) |
| Paper | | 78.50 | 70.00 | 8.50 |

Robustness:

* **All variant combinations** (ARC easy/challenge, TruthfulQA MC1/MC2, GPQA main/diamond, MMLU weighted/unweighted): the 6-benchmark mean drop ranges over 2.46 to 3.12 (Qwen3-4B) and 2.16 to 3.94 (Qwen3-8B). No choice of variants reaches the paper's magnitude.
* **Without GPQA** (5 benchmarks): 3.76 (Qwen3-4B; seeds 3.84, 4.05, 3.40) and 4.12 (Qwen3-8B; seeds 4.20, 3.83, 4.34). Qwen3-8B then drops on every benchmark in every seed; Qwen3-4B does not (LogiQA, seed 0: 0.00).
* **Absolute accuracies** are far below the paper's (46.9 vs. 75.7 and 47.8 vs. 78.5), as expected from log-likelihood scoring of instruction-tuned models (LogiQA is near chance for Qwen3-4B). This is why the decision rule tests the drop, not the level.

Files: [`results/full_20261201_192117/summary.json`](results/full_20261201_192117/summary.json) (every number above, plus all variant combinations), per-job `results_*.json` and `stdout_*.log` under [`results/full_20261201_192117/`](results/full_20261201_192117/), and [`jobs.json`](results/full_20261201_192117/jobs.json) (GPU, durations).

Compute: 8 jobs on one NVIDIA L40S each, run in parallel; 63 minutes wall time, 6.4 GPU-hours in total (19 to 63 minutes per job). Most of a typo job's time is the CPU-side typo rewrite (point 6 below).

## Plan (fixed before any model was run)

The sections from here to "Protocol" were written and committed **before any model was run**, so the analysis choices cannot have been tuned to the results. Later additions are marked as such.

## Sources and versions

* Code: [facebookresearch/Brittlebench](https://github.com/facebookresearch/Brittlebench) at `fc86103c275e3b6aab767003f7c46b98a815dcd7` (pinned on the claim card), used unchanged through its own `submit_job.run(...)`.
* lm-evaluation-harness **0.4.9.1**. The Brittlebench README names commit `0bb8406` (Jan 2025), but the scaffold calls functions that commit does not have (`lm_eval.utils.setup_logging`, the `--samples`/`--metadata` CLI arguments), so the authors must have used a later version. We checked every release: only the 0.4.9.x line has the full API the scaffold uses (0.4.10 removed `setup_parser`), and 0.4.9.2 added a log helper that crashes on the scaffold's renamed tasks. 0.4.9.1 (Aug 2025) is the one release that runs the scaffold unchanged.
* `gitpython` added: `src/brittlebench/perturbations/drop_options_perturbation.py` does `from git import List, Union, Optional, Tuple` (almost certainly meant `typing`). It works only if GitPython happens to be installed, which wandb used to pull in; current wandb does not.
* Full dependency lock: [`requirements.lock`](requirements.lock), resolved from [`requirements.in`](requirements.in) (the Brittlebench `pyproject.toml` constraints plus the two points above): vllm 0.10.0, torch 2.7.1, transformers 4.53.3, datasets 3.6.0, lm-eval 0.4.9.1.
* Models (from the authors' configs): `Qwen/Qwen3-4B-Instruct-2507` (`configs/qwen3_4B.yaml`) and `Qwen/Qwen3-8B` (`configs/qwen3_8B.yaml`).

## What the released code does, and how it differs from the paper

1. **Scoring.** Appendix C of the paper says MCQ answers were *generated*: a system prompt asks for free-form reasoning and an answer inside `<answer>…</answer>`, up to 32,768 tokens, and a custom harness filter extracts the letter. None of this (system prompt wiring, generative task configs, filter) is in the released repository. The released code runs the default lm-eval tasks, which score each option by **log-likelihood**. We run the released code, so our numbers are log-likelihood accuracies. Absolute accuracies will therefore differ from the paper's; the claim is about the *drop* caused by typos, which is what we test.
2. **Model name.** The paper says "Qwen3-4B"; the authors' config uses `Qwen3-4B-Instruct-2507`. We follow the config.
3. **Tensor parallelism and context length.** The authors' configs use `tensor_parallel_size=4`. We use 1 GPU, which does not change log-likelihoods beyond floating-point noise. On one GPU, vLLM cannot reserve KV cache for Qwen3-4B-Instruct-2507's default 262,144-token context (36 GiB needed, 22 GiB available on an L40S at the authors' `gpu_memory_utilization=0.7`; this is what failed the third smoke run). We set `max_model_len=8192` for both models. 0-shot MCQ prompts are far shorter (the longest prompt in our CPU test was about 2,300 characters), so nothing is truncated.
4. **Benchmark variants.** The paper names six benchmarks but not the lm-eval subtasks. Fixed in advance:

   | Benchmark | Primary task | Also run (sensitivity) |
   |---|---|---|
   | MMLU | `mmlu`, question-weighted mean of the 57 subjects | unweighted mean over subjects |
   | ARC | `arc_challenge` | `arc_easy` |
   | TruthfulQA | `truthfulqa_mc1` | `truthfulqa_mc2` |
   | MathQA | `mathqa` | |
   | GPQA | `gpqa_main_zeroshot` | `gpqa_diamond_zeroshot` |
   | LogiQA | `logiqa` | |

   The verdict uses the primary set. All combinations of the variants are reported as a robustness check.

   *Added after the plan above was committed, before any model result existed:* the scaffold splits the MMLU group into 57 renamed subtasks, so lm-eval reports no overall MMLU score, and the released analysis code does not aggregate it either. We rebuild it the way lm-eval's MMLU group does by default (weighted by number of questions) and report the unweighted subject mean as a sensitivity variant.

## Problems found in the released code

Found while getting the pipeline to run (each was confirmed on CPU in this sandbox with a tiny model before using any GPU):

1. **Wrong lm-eval version in the README** (see above).
2. **Undeclared GitPython dependency** via `from git import List, ...` (see above).
3. **`submit_job.run` shifts arguments for non-vllm backends.** It calls `notebook_launcher(run_eval, args)` with a tuple that skips `limit`, so `trust_remote_code=False` lands in `limit`, and lm-eval then evaluates 0 documents and fails. The vllm path (used here) passes keyword arguments and is unaffected.
4. **Failures are silent.** `run_eval` catches every exception and returns normally, so a failed run still exits with code 0. Our runner therefore checks that result files were written.
5. **One unavailable dataset fails every task in the run**, because lm-eval loads all tasks before evaluating. MathQA's loader downloads a zip from `math-qa.github.io`, outside the Hub. Our runner runs three task groups in separate processes (core six tasks, GPQA, MathQA).
6. **The typo rewrite is applied to every document of a task**, even when `--limit` is set, at about 50 ms per question (AugLy builds a new augmenter per word). A full typo run spends roughly 20 CPU-minutes on this before the GPU is used.
7. **Single-GPU memory:** see point 3 under "What the released code does".
8. **Modal image:** AugLy imports `python-magic`, which needs the system library `libmagic1` (absent from `debian-slim`).

## Protocol

* 0-shot, default typo setting (`rewrite_text_prompt_with_typos`: `aug_word_p=0.5`, `aug_char_p=0.5`, applied once per question). A CPU check of the authors' perturbation ([`typo_sanity_cpu.py`](typo_sanity_cpu.py), [log](logs/00_typo_sanity_cpu.log)) shows it is deterministic for a fixed seed and changes about 43% of words.
* Per model: one clean run, and typo runs with seeds 0, 1 and 2 (lm-eval's Python seed drives the typo sampling). The paper uses one typo draw; the extra seeds show how much the drop depends on the draw.
* Each (model, condition, seed) runs in its own Modal container, so no random state or datasets map-cache is shared between conditions.
* **Decision rule** (from the claim card): the claim is *verified* for a model if the 6-benchmark mean drop (averaged over seeds) is at least 3 points **and** every benchmark's drop is positive in every seed. *Falsified* if the mean drop is under 3 points or some benchmark does not drop. Matching the paper's absolute accuracies is not required, because the scoring method differs (point 1).
* Extra check: GPQA shuffles answer options with Python's `random` inside `process_docs`, before the typo rewrite runs. We check from the per-sample logs whether the gold position is the same in the clean and typo runs (if not, part of the GPQA drop could come from reshuffled options rather than typos).

  *Result of this check in the smoke run (Qwen3-4B, 20 items, seed 0), added after the smoke run and before any full-run result:* only 5 of 20 GPQA items kept their gold position between the clean and the typo run, which is what independent shuffles of 4 options give (25%). So in the authors' pipeline the GPQA change mixes typos with reshuffled options. The decision rule above is unchanged (it uses all six benchmarks, as the claim does); `analyze_results.py` additionally reports the 5-benchmark mean without GPQA and the gold-position agreement for every typo seed.

## Running

```bash
pip install modal
modal setup
modal secret create huggingface HF_TOKEN=<a Hugging Face token>
# GPQA is gated: accept its terms once at https://huggingface.co/datasets/Idavidrein/gpqa
modal run 2603.13285-brittlebench/modal_app.py --smoke     # 20 items per task, pipeline test
modal run 2603.13285-brittlebench/modal_app.py             # full run
python 2603.13285-brittlebench/analyze_results.py 2603.13285-brittlebench/results/<run_name>
```

GPU: one NVIDIA L40S per job. Full run: 8 jobs (2 models × (1 clean + 3 typo seeds)). Smoke run: 2 jobs (Qwen3-4B clean + typo seed 0, 20 items per task).

## Agent trace

The full Claude Code session that produced this reproduction (and the three others from the same session) is published, redacted for personal data, at [makarios19/repro-neurips2026-agent-trace](https://huggingface.co/datasets/makarios19/repro-neurips2026-agent-trace). Agent: Claude Code; the participant ran the GPU jobs and the uploads and approved each step.

## Logs and per-sample outputs

Every Modal run is kept, including the failed smoke runs, under [`results/`](results/):

| Run | Outcome |
|---|---|
| `smoke_20261201_153201` | All 8 jobs failed at import: AugLy needs `libmagic1` (absent from `debian-slim`). Fixed in the image. |
| `smoke_20261201_154804` | All jobs failed at import: undeclared GitPython dependency (`from git import List, ...`). Fixed by adding `gitpython`; testing the scaffold on CPU then showed the wrong lm-eval version (fixed: 0.4.9.1). |
| `smoke_20261201_172334` | vLLM could not start: KV cache for the 262,144-token default context does not fit one L40S. Fixed with `max_model_len=8192`. |
| `smoke_20261201_175202` | Succeeded (2 jobs, 20 items per task); surfaced the GPQA reshuffle. |
| `full_20261201_192117` | Succeeded (8 jobs, full benchmarks); the results above. |

Per-sample outputs (`samples_*.jsonl`, about 670 MB) are not in this repository. They are published in the dataset [makarios19/repro-2603.13285-brittlebench-logs](https://huggingface.co/datasets/makarios19/repro-2603.13285-brittlebench-logs), **except GPQA's**: the GPQA terms of use ask that its examples not be revealed in plain text online, and the per-sample files contain the questions. GPQA accuracies are reported; its per-sample files are withheld.

Secrets: the authors' scaffold prints `HF_TOKEN` in its argument table and wandb stores the environment; our runner never ships wandb files and redacts token values from every file before it leaves the container. We scanned all published files for token-like strings and personal data before publishing.
