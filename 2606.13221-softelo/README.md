---
title: Repro 2606.13221 Soft-Elo
emoji: 📏
colorFrom: blue
colorTo: green
sdk: static
pinned: false
license: apache-2.0
short_description: Reproduction of the Soft-Elo claim (verified)
tags:
  - ml-intern
  - reproducibility
  - reproduction
  - neurips-2026
  - arxiv-2606.13221
---

# Reproduction: Soft-Elo (arXiv 2606.13221, NeurIPS 2026)

**Paper:** *From Uncertain Judgments to Calibrated Rankings: Conformal Elo Estimation for LLM Evaluation*, Bora Kargi and David Salinas.
**Claim reproduced** (from the hackathon claim list):

> On LMArena 100K with leave-one-model-out evaluation over 55 models, replacing hard win/tie/loss labels with calibrated soft targets σ(β·s) lowers held-out Elo MAE against human Elo for all 8 judges, by 39–73% (mean 45.9 → 17.9 Elo; e.g. DeepSeek-V3.2 63.4 → 17.1, Qwen3-32B 27.5 → 16.7), while Spearman ρ changes by at most ±0.012.

**Falsified if:** Soft-Elo does not lower MAE for most judges, mean Soft-Elo MAE is above about 30 Elo, or ρ drops by more than about 0.02.

## Verdict: VERIFIED

Both the authors' pipeline and an independent re-implementation written from the paper reproduce the claim on the released annotations. With the authors' pipeline, all 8 judges improve and mean MAE goes from 45.85 to 17.87 Elo (paper: 45.9 to 17.9). Reductions span 39 to 73% and |Δρ| ≤ 0.012, and every per-model number matches the authors' saved results to within 1e-9. Our independent re-implementation gives the same picture (45.85 to 17.80 with the code's tie rule).

One discrepancy between the paper text and the code (it does not change the verdict): the paper (Sec. 5.1) says the soft target is applied to every battle, "including near-ties". The released code (`soft_tie_strategy="half"`) gives battles that the judge itself scores as a tie a target of 0.5 instead. The paper's Table 2 numbers come from the code's rule. With the rule as written in the text, Soft-Elo is slightly *better* on average (mean MAE 17.25), with reductions of 46 to 73%.

## What was run

All runs are CPU-only post-processing of released judge annotations. No judge model or API was called (the paper's annotation step is out of scope for this claim, as the claim card states).

| Step | What | Result |
|---|---|---|
| 1 | Authors' unit tests (`reproduction/tests`) | 15/15 pass |
| 2 | Authors' pipeline, `reproduce.py --suite main`, all 8 judges | 8/8 match authors' saved results; mean 45.85 → 17.87 |
| 3 | Independent re-implementation, rule from the paper text | all 8 judges improve, mean 45.85 → 17.25 |
| 4 | Independent re-implementation, rule from the code | matches the authors' per-model Elo to ≤ 0.04 Elo, mean 45.85 → 17.80 |

Inputs:

* Code: [kargibora/SoftElo](https://github.com/kargibora/SoftElo) at `b4d34712a3931a85ec7a2929d6ce7c63d5b2dfcf` (the commit pinned on the claim card).
* Data: [kbora/SoftElo](https://huggingface.co/datasets/kbora/SoftElo) at `6223cb4116d76a1bae376c0730df4d968d7172be` (the revision the code pins). The claim card pins `4608e45a…`. We checked that the 8 LMArena 100K annotation files have identical SHA-256 hashes in both revisions (the later commit only edits the dataset README), so the choice does not matter.
* Hardware: 4 vCPU, 15 GB RAM, Linux container, Python 3.12, packages from the authors' `uv.lock` (`uv sync --locked`).

## Results

### 1. Official pipeline

`uv run --project reproduction python reproduce.py --suite main --jobs 4` refits Hard-Elo and Soft-Elo for every judge from the annotations and compares each held-out model's judge Elo, human Elo and fitted β with the authors' saved per-model results (tolerance 1e-5).

| Judge | Matches authors' saved results | Max abs diff | Hard MAE (ours / paper) | Soft MAE (ours / paper) | Reduction | Δρ |
|---|---|---|---|---|---|---|
| DeepSeek-V3.2 | yes | 6.6e-10 | 63.4 / 63.4 | 17.1 / 17.1 | 73% | +0.003 |
| Gemma4-26B-A4B | yes | 5.4e-10 | 55.9 / 55.9 | 15.7 / 15.7 | 72% | -0.011 |
| Qwen3.5-27B | yes | 2.6e-10 | 46.0 / 46.0 | 13.6 / 13.6 | 70% | +0.003 |
| GPT-OSS-120B | yes | 1.4e-10 | 47.4 / 47.4 | 14.4 / 14.4 | 70% | -0.002 |
| Gemma4-E4B | yes | 6.7e-10 | 48.2 / 48.2 | 21.0 / 21.0 | 57% | +0.012 |
| Llama-3.3-70B | yes | 1.3e-10 | 43.9 / 43.9 | 24.5 / 24.5 | 44% | +0.004 |
| GPT-OSS-20B | yes | 1.3e-10 | 34.5 / 34.5 | 19.8 / 19.8 | 42% | +0.009 |
| Qwen3-32B | yes | 3.0e-10 | 27.5 / 27.5 | 16.7 / 16.7 | 39% | +0.005 |
| **Mean** | 8/8 | | **45.85 / 45.9** | **17.87 / 17.9** | 39–73% | max \|Δρ\| 0.012 |

All 8 judges match the authors' saved per-model results to within 1e-9 Elo. Total run time: 13 minutes on 4 vCPUs. Files: [`results/official/`](results/official/).

### 2. Independent re-implementation (paper text)

[`independent_softelo.py`](independent_softelo.py) is written from Sec. 3.1 (Eq. 1), Sec. 5.1 (Eqs. 5 and 6) and Appendix A.8 (Algorithm 1). It does not import any of the authors' code; it only reads the released parquet files. Per held-out model m: fit β on human non-tie battles not involving m, fit anchor strengths on battles not involving m, then fit m's strength on its own battles with anchors fixed, for human labels, judge hard labels and soft targets. λ = 0.01, Elo = 1500 + 400/ln 10 · θ.

| Judge | β (ours / paper) | Hard MAE (ours / paper) | Soft MAE (ours / paper) | Reduction | Δρ (ours / paper) |
|---|---|---|---|---|---|
| DeepSeek-V3.2 | 0.358 / 0.36 | 63.4 / 63.4 | 17.0 / 17.1 | 73% | +0.003 / +0.003 |
| Gemma4-26B-A4B | 0.536 / 0.54 | 56.0 / 55.9 | 15.8 / 15.7 | 72% | −0.011 / −0.011 |
| Qwen3.5-27B | 0.599 / 0.60 | 46.0 / 46.0 | 15.6 / 13.6 | 66% | +0.002 / +0.003 |
| GPT-OSS-120B | 0.580 / 0.58 | 47.4 / 47.4 | 14.4 / 14.4 | 70% | −0.004 / −0.002 |
| Gemma4-E4B | 0.380 / 0.38 | 48.2 / 48.2 | 20.2 / 21.0 | 58% | +0.011 / +0.012 |
| Llama-3.3-70B | 0.408 / 0.41 | 43.9 / 43.9 | 23.6 / 24.5 | 46% | +0.008 / +0.004 |
| GPT-OSS-20B | 0.461 / 0.46 | 34.4 / 34.5 | 17.5 / 19.8 | 49% | +0.008 / +0.009 |
| Qwen3-32B | 0.497 / 0.50 | 27.5 / 27.5 | 13.9 / 16.7 | 49% | +0.002 / +0.005 |
| **Mean** | | **45.85 / 45.9** | **17.25 / 17.9** | 46–73% | max \|Δρ\| 0.011 |

Files: [`results/independent_paper_text/`](results/independent_paper_text/).

### 3. Independent re-implementation (code's tie rule)

Same script with `--judge-tie-policy half`: battles where the judge's own verdict is a tie keep target 0.5.

| Judge | Hard MAE (ours / paper) | Soft MAE (ours / paper) | Reduction | Δρ (ours / paper) |
|---|---|---|---|---|
| DeepSeek-V3.2 | 63.4 / 63.4 | 17.1 / 17.1 | 73% | +0.001 / +0.003 |
| Gemma4-26B-A4B | 56.0 / 55.9 | 15.7 / 15.7 | 72% | −0.012 / −0.011 |
| Qwen3.5-27B | 46.0 / 46.0 | 13.6 / 13.6 | 70% | +0.002 / +0.003 |
| GPT-OSS-120B | 47.4 / 47.4 | 14.4 / 14.4 | 70% | −0.003 / −0.002 |
| Gemma4-E4B | 48.2 / 48.2 | 20.8 / 21.0 | 57% | +0.011 / +0.012 |
| Llama-3.3-70B | 43.9 / 43.9 | 24.4 / 24.5 | 44% | +0.005 / +0.004 |
| GPT-OSS-20B | 34.4 / 34.5 | 19.7 / 19.8 | 43% | +0.008 / +0.009 |
| Qwen3-32B | 27.5 / 27.5 | 16.7 / 16.7 | 39% | +0.005 / +0.005 |
| **Mean** | **45.85 / 45.9** | **17.80 / 17.9** | 39–73% | max \|Δρ\| 0.012 |

Against the authors' saved per-model results (`results/main91/*/heldout_models_decisive.csv` in the dataset), our soft judge Elo differs by at most 0.04 Elo and β is identical. Our human reference Elo differs by up to 0.9 Elo per model and our hard judge Elo by up to 1.5 Elo, which moves per-judge MAE by at most 0.2. We did not trace this last small gap.

Files: [`results/independent_code_tie_half/`](results/independent_code_tie_half/).

## Scope and caveats

* **Released annotations only.** We did not regenerate judge scores (that needs about 25,000 battles × 2 orders per judge through the judge models). The claim card scopes the claim to the released annotations.
* **The comparison with the authors' saved results is not fully independent.** Step 2 checks the code against the authors' own saved outputs. Steps 3 and 4 are the independent check.
* **The conformal-interval results (Table 3) and LMArena 140K were not part of this claim** and were not run.

## Agent trace

The full Claude Code session that produced this reproduction (and the three others from the same session) is published, redacted for personal data, at [makarios19/repro-neurips2026-agent-trace](https://huggingface.co/datasets/makarios19/repro-neurips2026-agent-trace). Agent: Claude Code; the participant ran the GPU jobs and the uploads and approved each step.

## Logs

Every run is logged, including the failed one:

* [`logs/01_official_main.log`](logs/01_official_main.log): authors' pipeline. The first attempt stalled because this sandbox blocked the Hugging Face file CDN. It was killed after we allowed the CDN host, then rerun from scratch, and the log was overwritten by the rerun.
* [`logs/02a_independent_FAILED_label_convention_bug.log`](logs/02a_independent_FAILED_label_convention_bug.log): our first independent run. We read the preference columns as "1 = A wins", but the release uses "0 = A wins". Hard-Elo was unaffected (the flip is symmetric), but β collapsed to 0. Fixed in the next run.
* [`logs/02b_independent.log`](logs/02b_independent.log): independent run, paper-text rule.
* [`logs/03_independent_tie_half.log`](logs/03_independent_tie_half.log): independent run, code rule. The run ended with a crash in the final `print` of the aggregate (rounding a string); the result files had already been written, and the print was fixed afterwards.

## Re-running

One script reruns everything (needs `git` and [`uv`](https://docs.astral.sh/uv/); CPU only, about 15 minutes on 4 cores):

```bash
./run_all.sh
```

It clones the authors' code at the pinned commit, builds the environment from their `uv.lock` (copied in [`env/`](env/)), runs their unit tests and pipeline, summarises the pipeline output with [`summarize_official.py`](summarize_official.py), and runs [`independent_softelo.py`](independent_softelo.py) with both tie rules. Everything lands in `./rerun/`.
