# Reproduction: Brittlebench typo drop (arXiv 2603.13285)

**Paper:** *Brittlebench: Quantifying LLM robustness via prompt sensitivity* (Meta FAIR).
**Claim reproduced** (from the hackathon claim list):

> In the 0-shot setting, applying AugLy typos (default settings) lowers mean accuracy over six MCQ benchmarks for every model tested: by 7.08–9.32 points for the six open-weight models (e.g. Qwen3-4B 75.71 → 66.44, Qwen3-8B 78.50 → 70.00, …).

**Falsified if:** re-running Qwen3-4B or Qwen3-8B (0-shot) on the six benchmarks with and without the default typo perturbation, the mean accuracy drop is under about 3 points, or the drop is not consistently positive across the benchmarks.

## Status: plan fixed, runs pending

This section was written and committed **before any model was run**, so the analysis choices below cannot have been tuned to the results.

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
