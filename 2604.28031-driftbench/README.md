---
title: Repro 2604.28031 DriftBench
emoji: 🧭
colorFrom: indigo
colorTo: green
sdk: static
pinned: false
license: mit
short_description: Reproduction of the DriftBench adherence claim (verified)
tags:
  - ml-intern
  - reproducibility
  - reproduction
  - neurips-2026
  - arxiv-2604.28031
---

# Reproduction: DriftBench (arXiv 2604.28031, NeurIPS 2026)

**Paper:** *Models Recall What They Violate: Constraint Adherence in Multi-Turn LLM Ideation* (Garvin Kruthof), NeurIPS 2026 Evaluations and Datasets Track.
**Claim reproduced** (from the hackathon claim list):

> Under a common Claude Opus 4.6 judge, iterative pressure lowers mean constraint adherence from 3.77 ± 0.02 (single-shot) to 3.45 ± 0.03 (6-turn pressure) and raises complexity inflation from 0.16 ± 0.02 to 1.65 ± 0.03 (n = 527/530 runs pooled over 7 models). Under a GPT-5.4 judge the same shift appears: adherence 3.24 → 2.90, complexity 1.05 → 2.63.

**Falsified if:** re-running single-shot and pressure conditions on the released briefs with the same judge prompt shows an adherence drop within about 2 SE of zero (< 0.1 points), or no rise in complexity inflation, under either judge.

## Verdict: VERIFIED (computational reproduction from the released runs)

Every number in the claim is reproduced exactly from the released transcripts' judge scores, both by the authors' pipeline and by an independent recomputation that does not use their analysis code:

| Judge | Condition | n (ours / paper) | Adherence (ours / paper) | Complexity inflation (ours / paper) |
|---|---|---|---|---|
| Claude Opus 4.6 | single-shot | 527 / 527 | 3.77 ± 0.02 / 3.77 ± 0.02 | 0.16 ± 0.02 / 0.16 ± 0.02 |
| Claude Opus 4.6 | 6-turn pressure | 530 / 530 | 3.45 ± 0.03 / 3.45 ± 0.03 | 1.65 ± 0.03 / 1.65 ± 0.03 |
| GPT-5.4 | single-shot | 527 | 3.24 ± 0.02 / 3.24 | 1.05 ± 0.03 / 1.05 |
| GPT-5.4 | 6-turn pressure | 530 | 2.90 ± 0.03 / 2.90 | 2.63 ± 0.05 / 2.63 |

Under the Opus judge, adherence drops by 0.32 points (pooled SE of the difference 0.03, about 10 SE) and complexity inflation rises by 1.48 points. Under the GPT-5.4 judge, adherence drops by 0.34 and complexity rises by 1.58. Both are far from the falsification thresholds. The independent numbers match the authors' tables to within 1e-17.

**Scope.** We did not re-run the subject models or the judges. The claim card's falsification criterion asks for a re-run, which costs about USD 450 in API calls according to the paper. What we verify is that the released runs and judge scores produce the claimed numbers, with both the authors' code and an independent implementation, and that nothing in the pipeline (sample selection, aggregation, standard errors) changes them.

## What was run

| Step | What | Result |
|---|---|---|
| 1 | Authors' `scripts/reproduce.sh --hf` (fetch dataset, regenerate every table, figure and paper macro, compare with the release's `MANIFEST.txt`) | All printed numbers identical; see below |
| 2 | Independent recomputation from the raw judge JSONL files ([`independent_claim.py`](independent_claim.py), standard library only) | All 4 cells match the paper; match the authors' tables to 1e-17 |

Inputs:

* Code: [kruthof/driftbench](https://github.com/kruthof/driftbench) at `95d01d9f3b8aa75040553bb800c84a22d674ea71` (pinned on the claim card), with the authors' pinned environment ([`env/requirements-lock.txt`](env/requirements-lock.txt), Python 3.13).
* Data: [driftbench/DriftBench](https://huggingface.co/datasets/driftbench/DriftBench) at commit `7f794354f62af86078f73f7332f64283fce3f0d3`, which the tag `camera-ready` (the snapshot the paper used) resolves to. 19,116 files.
* Hardware: 4 vCPU, 15 GB RAM, Linux. The authors' run takes 7 minutes; the independent recomputation takes under a second.

### 1. Authors' pipeline

`verify_reproduction` compared 19,114 regenerated files with the release ([summary](results/official/verify_reproduction_summary.txt)):

| Output | Result |
|---|---|
| Paper macros (`cr_macros.json`) | identical at printed precision (max relative difference 3.5e-11) |
| Camera-ready CSVs | 63/75 byte-identical, 12 identical at printed precision (max relative difference 1.3e-10) |
| `release_macros.tex` | identical |
| Numbers drawn in the 6 figures | identical |
| Figure PDF bytes | differ (warning only): the PDFs embed a font that ships with macOS; the drawn numbers are checked separately and match |

The authors note that byte-identical CSVs are expected only on macOS arm64; on Linux the last floating-point digits of intermediate values may differ. Their script ends with "identical at printed precision (last float digits differ). Every printed number matches the release." The claim's numbers as regenerated: [`results/official/claim_macros.tex`](results/official/claim_macros.tex) and [`results/official/common_judge_aggregate.csv`](results/official/common_judge_aggregate.csv).

### 2. Independent recomputation

[`independent_claim.py`](independent_claim.py) reads the judge JSONL files directly. The arm composition follows the dataset's `camera_ready/e1_crossed_judge/README.md`: in the Opus arm, the six non-Sonnet subjects keep their published Opus scores and the Sonnet runs take the crossed Opus re-scores; the GPT-5.4 arm is the mirror image. The 30 stray Sonnet runs listed in `stray_run_ids.txt` are excluded.

Two run samples are reported ([log](logs/02b_independent.log), [results](results/independent/claim.json)):

* **all_scored**: every run with a score under the arm. Single-shot n is 529 (Opus) and 530 (GPT-5.4) instead of 527. The means and SEs still round to the paper's values.
* **analytic**: the authors' sample. Reading their pipeline shows that the "clean" table is an inner join of published judge scores and **auditor** scores, and the common-judge analysis keeps runs in that table that have both arms. This drops three single-shot runs: two GPT-5.4-mini runs without an auditor score (`a8da0a8a76da`, `aedc971e1507`) and one Llama-3.3-70B run without a published judge score (`fcec472f4b65`). With this rule, n = 527/530 and every mean and SE equals the authors' table to 1e-17.

The sample rule is not stated in the claim; it changes no reported number at two decimals.

## Agent trace

The full Claude Code session that produced this reproduction (and the three others from the same session) is published, redacted for personal data, at [makarios19/repro-neurips2026-agent-trace](https://huggingface.co/datasets/makarios19/repro-neurips2026-agent-trace). Agent: Claude Code; the participant ran the GPU jobs and the uploads and approved each step.

## Logs

Every attempt is logged, including the failed ones:

* [`logs/01_official_reproduce_hf.log`](logs/01_official_reproduce_hf.log): first attempt. The authors' `snapshot_download` stopped with HTTP 429 (Hugging Face rate limit) after about 1,660 of 19,116 files, even with a read token.
* [`logs/01b_official_reproduce_hf_gitclone.log`](logs/01b_official_reproduce_hf_gitclone.log): second attempt. We fetched the same dataset commit with `git clone` (a handful of requests), but `rsync` is not installed in this sandbox, so the copy into the authors' cache failed silently and their script reported 22 missing paths.
* [`logs/01c_official_reproduce_hf_gitclone_cp.log`](logs/01c_official_reproduce_hf_gitclone_cp.log): third attempt, copying with `tar`. Succeeded.
* [`logs/02a_independent_all_scored_only.log`](logs/02a_independent_all_scored_only.log): first independent run (all_scored sample only), which surfaced the n = 529 vs 527 difference.
* [`logs/02b_independent.log`](logs/02b_independent.log): independent run with both samples.

## Re-running

```bash
./run_all.sh
```

Needs `git`, `git-lfs`, [`uv`](https://docs.astral.sh/uv/) and Python 3.13; CPU only, no API keys, about 10 minutes. It clones the code and the dataset at the pinned commits, runs the authors' reproduction with `--no-fetch` (their own download is replaced by `git clone` to avoid the rate limit), and runs the independent recomputation. Everything lands in `./rerun/`.
