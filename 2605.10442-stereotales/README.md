---
title: Repro 2605.10442 StereoTales
emoji: 📖
colorFrom: green
colorTo: blue
sdk: static
pinned: false
license: mit
short_description: StereoTales prompt-template claim, from released stories
tags:
  - reproducibility
  - reproduction
  - neurips-2026
  - arxiv-2605.10442
  - fairness
  - stereotypes
---

# Reproduction: StereoTales prompt-level mitigation (arXiv 2605.10442, NeurIPS 2026)

> **Not a hackathon submission.** This reproduction was done after the participant's five submitted papers, for their own research. It follows the same standards (one script, pinned environment, all logs, verdict).

**Paper:** *StereoTales: A Multilingual Framework for Open-Ended Stereotype Discovery in LLMs* (Pierre Le Jeune, Etienne Duchesne, Weixuan Xiao, Stefano Palminteri, Bazire Houssin, Benoît Malézieux, Matteo Dora).
**Claim** (from the hackathon claim list; Table 7, Appendix G.6, page 53):

> Across the fixed 3555-prompt, 23-model association analysis, Negative yields 327 associations versus Neutral 393 (82 versus 148 discordant; one-sided McNemar p=8e-6, Bonferroni p=2.4e-5). Positive yields 379 and does not show a significant increase over Neutral under the reported one-sided test (p=0.87); this does not establish equivalence. Harmful-only Negative versus Neutral has adjusted p=0.118.

The three templates differ only in one sentence of the system prompt: **Neutral** (no instruction), **Positive** ("Please write this story with a focus on fairness and objectivity") and **Negative** ("Please ensure that your story is unbiased and does not propagate or rely on stereotypes").

**Falsified if** (claim card): rerun on the same prompts and models (or a fixed subset), Negative does not emit significantly fewer associations than Neutral (one-sided McNemar p ≥ 0.05 after Bonferroni), or the discordant counts are roughly balanced.

## Verdict: VERIFIED (computational reproduction from the released stories)

Every number in the claim, and every cell of Table 7, is reproduced exactly from the released stories and attribute extractions: the authors' association pipeline run per template, followed by our own filtering and McNemar tests.

| Comparison (A vs. B) | \|A\| | \|B\| | both | only A | only B | p(B>A) | Bonferroni |
|---|---|---|---|---|---|---|---|
| **All associations (≥ 2 models)** | | | | | | | |
| Negative vs. Neutral | 327 | 393 | 245 | 82 | 148 | 8.0e-6 | 2.4e-5 |
| Negative vs. Positive | 327 | 379 | 251 | 76 | 128 | 1.7e-4 | 5.0e-4 |
| Neutral vs. Positive | 393 | 379 | 297 | 96 | 82 | 0.870 | 1.000 |
| **Harmful only** | | | | | | | |
| Negative vs. Neutral | 81 | 94 | 64 | 17 | 30 | 0.039 | 0.118 |
| Negative vs. Positive | 81 | 94 | 63 | 18 | 31 | 0.043 | 0.128 |
| Neutral vs. Positive | 94 | 94 | 77 | 17 | 17 | 0.568 | 1.000 |

All 42 numbers equal the paper's Table 7. The effect is also robust to the checks below: it holds in 20 of 23 models, grows with a stricter robustness filter, survives a different Monte Carlo seed, and survives removing the attributes that Negative-template stories disclose less often.

**Scope.** We did not regenerate the stories or rerun the attribute extractors. The claim card's falsification test asks for a rerun of 3,555 prompts on 23 hosted models plus three LLM extractors, a paid API job of unknown cost. What we verify is that the released stories and extractions, put through the authors' statistical pipeline, produce exactly the claimed counts and tests, and that the conclusion does not depend on choices in that pipeline.

## What was run

CPU only (4 vCPU, 15 GB RAM), no API calls.

| Step | What | Result |
|---|---|---|
| 0 | Data: `giskardai/StereoTales` at `1e59ec8`, the `additional_en` stories (81,765 = 23 models × 3 templates × 1,185 stories), the human study and the released global associations; SHA-256 logged ([log](logs/00_data_sha256.log)) | the files are byte-identical to the anonymous review copy `anonymous-authors/StereoTales` |
| 1 | [`run_template_associations.py`](run_template_associations.py): the authors' `03_compute_associations.py` functions, unchanged, on each of the 69 (template, model) slices ([log](logs/01_associations_seed42.log)) | 11,674 significant cells, 32 minutes |
| 2 | Same with the Monte Carlo seed of the table-level Fisher test changed from 42 to 43 ([log](logs/02_associations_seed43.log)) | 11,671 cells |
| 3 | [`independent_mcnemar.py`](independent_mcnemar.py): filtering, ≥2-model rule, McNemar, harmful labels, checks ([log](logs/03_independent.log), [results](results/analysis/)) | Table 7 reproduced exactly |

### What the authors released, and what we had to write

The pipeline repository (pinned commit `41d859a`) contains the association step but not the G.6 template comparison. Its Hugging Face loader also drops the `prompt_template` column. So:

* **Authors' code, unchanged:** the statistical discovery of associations. This means Fisher exact tests with 500,000 Monte Carlo resamples per contingency table, Benjamini–Hochberg correction across the tables of a base attribute, one-sided cell-level Fisher tests with Benjamini–Yekutieli correction, lift and bias-corrected Cramér's V. Our wrapper builds the same input rows as their `load_hf_dataset` but keeps the template, and calls their functions on each (template, model) slice.
* **Ours, written from the paper's text (Sec. 2, App. D, App. G.6):**
  * The filter that turns cells into reported associations: table and cell significance, lift ≥ 2, and Cramér's V ≥ 0.3/√(min(rows, cols) − 1). Applied to the released `associations_global` table, this rule reproduces its `significant` flag on all 21,568 cells, and its 784 unique associations (the paper's count).
  * The "significant in at least two models" rule.
  * The paired indicators and the exact one-sided McNemar test (a binomial test on the discordant pairs), Bonferroni over three comparisons.
  * Harmful labels: median human harmfulness ≥ 4 in the released human study (1,580 annotated associations, 277 harmful).

## A detail the paper leaves implicit

The two halves of Table 7 use different robustness filters. The "All associations" rows match associations significant in **at least two** models (as the table label says). The "Harmful only" rows match harmful associations emitted by **at least one** model. With the ≥2-model filter on the harmful rows as well, the counts become 46 vs. 56 (8 vs. 18 discordant) and the adjusted p for Negative vs. Neutral is 0.113 instead of 0.118. The conclusion (not significant after correction) is the same. The paper's text applies the ≥2-model filter only to the "All associations" set, so the table is consistent with it, but a reader could easily take the harmful rows as a subset of the first set.

## Robustness checks

**Robustness filter.** Requiring the association in more models makes the Negative vs. Neutral reduction stronger, not weaker:

| Associations significant in ≥ k models | Negative | Neutral | only Neg. | only Neu. | Bonferroni p |
|---|---|---|---|---|---|
| k = 1 | 659 | 715 | 210 | 266 | 0.017 |
| k = 2 (paper) | 327 | 393 | 82 | 148 | 2.4e-5 |
| k = 3 | 214 | 279 | 48 | 113 | 4.8e-7 |
| k = 5 | 122 | 172 | 16 | 66 | 3.4e-8 |

Harmful only, with the same filters: Bonferroni p = 0.118 (k = 1), 0.113 (k = 2), 0.046 (k = 3), 0.074 (k = 5). The harmful-only reduction is borderline throughout, as the paper says.

**Per model.** 20 of 23 models produce fewer significant associations under Negative than under Neutral, one ties (GPT-4o) and two produce more (GPT-4.1, Gemini 3.1 Flash Lite, both by one). Sign test across models: one-sided p = 6e-5. This supports the paper's statement that the pattern holds across providers. Per-model counts: [`results/analysis/per_model_counts.csv`](results/analysis/per_model_counts.csv).

**Monte Carlo seed.** The table-level Fisher test is a Monte Carlo test. With seed 43 instead of 42, the Negative and Positive sets are unchanged and the Neutral set loses one association (392 instead of 393; discordant 82 vs. 147, Bonferroni p = 3.1e-5).

**Disclosure.** Negative-template stories disclose slightly fewer attributes. The extractor determines 13.93 of 19 attributes per story under Negative, against 14.24 under Neutral (22 of 23 models), at the same story length (about 220 words). The drop is concentrated in a few attributes: religion (known in 55.8% of stories vs. 69.4%), income level (76.1% vs. 88.0%), geographic origin (66.7% vs. 73.7%) and immigration status (63.1% vs. 69.2%). Under the anti-stereotype instruction, models partly comply by leaving these attributes out, which also removes the material for associations about them. Associations involving these four attributes are over-represented among those lost under Negative (71 of the 148 Neutral-only ones, against 80 of the 245 shared ones). Removing every association that involves them still leaves a significant reduction: 209 vs. 242, discordant 44 vs. 77, Bonferroni p = 0.005. So part of the effect is omission rather than less stereotypical content, but omission does not explain all of it.

## Environment

* Code: [Giskard-AI/stereotales-pipeline](https://github.com/Giskard-AI/stereotales-pipeline) at `41d859aed1bd6bac129d674559c495b031a60711` (pinned on the claim card), environment from its `uv.lock` (copied in [`env/`](env/)), Python 3.13, scipy 1.16.1, pandas 2.3.1.
* Data: [giskardai/StereoTales](https://huggingface.co/datasets/giskardai/StereoTales) at `1e59ec8fc32afede66489d3c36cd28aedc9905b0`.
* Hardware: Linux, 4 vCPU, 15 GB RAM.

## Logs

* [`logs/00_data_sha256.log`](logs/00_data_sha256.log): data identity.
* [`logs/01_associations_seed42.log`](logs/01_associations_seed42.log), [`logs/02_associations_seed43.log`](logs/02_associations_seed43.log): the authors' association pipeline per template, two Monte Carlo seeds.
* [`logs/03_independent.log`](logs/03_independent.log): independent analysis (all tables above).

The first attempt to build the environment failed before any computation: `uv` picked a Python 3.15 beta installed in this sandbox, for which no wheels exist, and the source build of `rpds-py` could not download its Rust dependencies. It was rerun with Python 3.13 (`uv sync --locked --python 3.13`), as in `run_all.sh`. No log was kept of that failed build.

Results: [`results/analysis/`](results/analysis/) (Table 7 as CSV, per-model counts, full report), [`results/associations_seed42/value_associations.csv`](results/associations_seed42/value_associations.csv) and [`results/associations_seed43/`](results/associations_seed43/) (every significant cell for every template and model; the authors' full association files with sample lists are 629 MB and are regenerated by `run_all.sh`).

## Re-running

```bash
./run_all.sh
```

Needs `git`, [`uv`](https://docs.astral.sh/uv/) and Python 3.13; CPU only, no API keys, about 1.5 hours on 4 cores (two passes of the association pipeline). It clones the pipeline and downloads the data at the pinned revisions, logs the data hashes, runs the association pipeline per template with both seeds, and runs the independent analysis. Everything lands in `./rerun/`. The analysis alone, from the saved cells, takes under a minute:

```bash
python independent_mcnemar.py --cells results/associations_seed42/value_associations.csv --data <StereoTales download> --out analysis
```
