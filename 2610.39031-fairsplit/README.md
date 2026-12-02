---
title: Repro 2610.39031 FairSplit
emoji: ⚖️
colorFrom: red
colorTo: gray
sdk: static
pinned: false
license: mit
short_description: FairSplit COMPAS fairness claim (falsified)
tags:
  - ml-intern
  - reproducibility
  - reproduction
  - neurips-2026
  - arxiv-2610.39031
  - fairness
---

# Reproduction: FairSplit on COMPAS (arXiv 2610.39031, NeurIPS 2026)

**Paper:** *FairSplit: Decomposing the Embedding Space for Fair Classification* (Andrii Shkabrii, Anna Beer, Ylli Sadikaj, Claudia Plant).
**Claim reproduced** (from the hackathon claim list; Table 3, page 8):

> On COMPAS with a 4-group intersectional (gender × age) sensitive attribute, FairSplit attains ABCC 1.2 ± 0.4. This is below HSIC(Y, S) at 6.7 ± 0.7, AdvDebias at 13.9 ± 3.1 and ERM at 17.9 ± 1.8, while all methods keep ≥95% of ERM's validation AP (FairSplit test AP 66.8 vs. 67.9 for HSIC(Y, S)).

**Falsified if** (claim card): with the same protocol (≥95% of ERM's validation AP, lowest validation ΔDP selected), FairSplit's mean ABCC over 5 seeds is not clearly below HSIC(Y, S)'s (gap under about 2 points or within one seed std), or FairSplit only reaches low ABCC by falling below the 95%-of-ERM AP threshold.

## Verdict: FALSIFIED

The table reproduces, but the comparison does not survive the paper's own selection protocol.

1. **The shipped configurations reproduce Table 3.** With the authors' code, configs and locked environment (CPU, 5 seeds), ABCC is ERM 18.0, AdvDebias 13.5, HSIC(Y, S) 6.7 and FairSplit 2.1 (paper: 17.9, 13.9, 6.7, 1.2). Every method passes the 95%-of-ERM AP gate, and the gap between HSIC and FairSplit (4.6 points) passes the claim card's test. Five further seeds (5 to 9) give the same picture (gap 5.2).
2. **The same protocol, applied to a wider search, reverses the order.** The paper does not list its grids, only the selected values (HSIC λ = 200). We applied the stated rule (keep configurations whose mean validation AP is ≥95% of ERM's, pick the lowest mean validation ΔDP) to 15 HSIC settings and 16 FairSplit settings. The rule selects **HSIC λ = 3200 with test ABCC 0.57 ± 0.15** and **FairSplit σ = 1 with test ABCC 1.07 ± 0.50**. On seeds 5 to 9 the same two configurations give 0.50 ± 0.18 and 1.32 ± 0.44. HSIC λ = 1600, which clears the AP gate with more room, also beats FairSplit (1.23 ± 0.19 on seeds 0 to 4; 1.14 ± 0.35 on seeds 5 to 9). FairSplit's ABCC is therefore not below HSIC's under the claim card's protocol, which is the card's falsification condition.
3. **Most of FairSplit's ABCC advantage comes from the spread of its scores.** ABCC is measured in probability units, while the utility gate (AP) only looks at ranks. FairSplit's predicted probabilities are squeezed into a narrow band (test score std 4.7 points, against 14.1 for HSIC λ = 200 and 19.4 for ERM). After Platt recalibration on the validation split, the shipped configurations give FairSplit 7.1 and HSIC 9.0 (gap 1.9, under the card's 2-point threshold). On pooled ranks, FairSplit is worse than HSIC (21.6 vs 16.5). The configurations selected in point 2 reach their low ABCC the same way (score std 1.25 for HSIC λ = 3200 and 2.4 for FairSplit σ = 1).

So the specific numbers in the claim are reproducible from the released code, but the claim's substance, that FairSplit is fairer than HSIC(Y, S) under the paper's protocol, does not hold once HSIC's λ is searched over a wider range.

## What was run

All runs are CPU-only (4 vCPU, 15 GB RAM), about 20 seconds per training run. The authors used one A100; nothing in the tabular setting needs it.

| Step | What | Result |
|---|---|---|
| 0 | Data: ProPublica `compas-scores-two-years.csv` at `bafff5d`, SHA-256 logged ([log](logs/00_data_sha256.log)) | n = 5,278; groups 58.8 / 21.7 / 14.6 / 5.0 %, as in the paper's Table 7 |
| 1 | Authors' `train.py` on the four COMPAS configs, 5 seeds each, and their `scripts/summarize.py` ([log](logs/01_official_train.log), [summary](results/official/summary.txt)) | Table 3 reproduced (below) |
| 2 | Same runs through [`run_predictions.py`](run_predictions.py), which saves every model's validation and test predictions ([log](logs/02_predictions_main.log)) | bit-identical to step 1 (max difference 0) |
| 3 | Selection-rule sweep: 14 HSIC, 6 AdvDebias, 5 FairSplit settings × 5 seeds ([log](logs/03_predictions_sweep.log)) | the paper's rule picks HSIC λ = 3200 |
| 4 | Shipped configs on seeds 5 to 9 ([log](logs/04_predictions_seeds5-9.log)) | same ordering as step 1 |
| 5 | Wider FairSplit search (its other four hyperparameters) and HSIC λ = 6400 ([log](logs/07_predictions_extra.log)) | the rule picks FairSplit σ = 1 (ABCC 1.07); HSIC λ = 6400 fails the AP gate |
| 6 | Seeds 5 to 9 for the configurations selected in steps 3 and 5 ([log](logs/08_predictions_check_seeds5-9.log)) | HSIC λ = 3200 0.50, FairSplit σ = 1 1.32 |
| 7 | [`independent_analysis.py`](independent_analysis.py) on all saved predictions ([seeds 0 to 4](logs/05_independent_seeds0-4.log), [seeds 5 to 9](logs/06_independent_seeds5-9.log)) | all tables in this report |

### Independent parts

The training is the authors' code; we did not re-implement FairSplit. What is independent of their code:

* **Data.** `independent_analysis.py` rebuilds the COMPAS sample from the raw CSV with its own filter and reproduces the paper's Table 7 exactly (n = 5,278, target 53.0 / 47.0, groups 58.8 / 21.7 / 14.6 / 5.0).
* **Metrics.** AP, ΔDP and ABCC are recomputed from the saved predictions with our own code (numpy and pandas only; ABCC as the exact area between the two empirical CDFs instead of a 10,000-point grid). They agree with the authors' metric code on the same predictions to within 0.001 percentage points.
* **Selection rule and scale checks.** The sweep, the selection, Platt recalibration and the rank-based ABCC are ours.

## Results

### 1. Shipped configurations (Table 10/11 hyperparameters), test split

| Method | ABCC (ours / paper) | AP (ours / paper) | ΔDP (ours / paper) | val AP | Seeds 5–9: ABCC |
|---|---|---|---|---|---|
| ERM | 18.0 ± 1.6 / 17.9 ± 1.8 | 69.1 ± 2.4 / 69.1 ± 2.4 | 35.6 ± 3.7 / 35.2 ± 3.3 | 71.14 | 18.6 ± 2.0 |
| AdvDebias | 13.5 ± 3.2 / 13.9 ± 3.1 | 68.4 ± 2.1 / 68.4 ± 2.1 | 25.9 ± 7.9 / 26.4 ± 7.7 | 70.35 | 15.6 ± 3.0 |
| HSIC(Y, S) | 6.7 ± 0.4 / 6.7 ± 0.7 | 68.0 ± 2.3 / 67.9 ± 2.3 | 19.7 ± 4.6 / 20.5 ± 3.1 | 69.97 | 7.2 ± 1.3 |
| FairSplit | **2.1 ± 0.9** / 1.2 ± 0.4 | 67.1 ± 3.1 / 66.8 ± 2.4 | 25.8 ± 9.9 / 16.8 ± 3.6 | 68.83 | **2.0 ± 0.5** |

Mean ± std (population std, as the authors' `summarize.py`) over seeds 0 to 4. AP gate: 95% of ERM's validation AP = 67.59; all four methods pass. Baseline numbers match the paper closely. FairSplit's ABCC is higher than the paper's (2.1 vs 1.2) and its ΔDP is much higher (25.8 vs 16.8), but on these configurations the claim card's test passes: the gap to HSIC is 4.6 points (seeds 5 to 9: 5.2), well above 2 points and above either method's seed std.

### 2. The paper's selection rule on a wider search (seeds 0 to 4)

Rule (paper, Sec. 4 and Table 10): among configurations whose mean validation AP is ≥95% of ERM's (≥ 67.59), select the one with the lowest mean validation ΔDP. The HSIC, AdvDebias and FairSplit ρ_f grids were fixed and committed (commit `d5bf5df`) before any sweep result was read. The wider FairSplit search (its λ_f, λ_s, ρ_s and σ, one at a time around Table 11, as in the paper's Sec. 4.5) was added after we saw that the rule picks HSIC λ = 3200, to give FairSplit a comparable search. Full table: [`results/analysis_seeds0-4/sweep.csv`](results/analysis_seeds0-4/sweep.csv).

| Method | Config | val AP | val ΔDP | test ABCC | test AP | test ΔDP | score std |
|---|---|---|---|---|---|---|---|
| HSIC(Y, S) | λ = 200, σ = 1 (paper's pick) | 69.97 | 17.14 | 6.68 ± 0.42 | 68.03 | 19.65 | 14.1 |
| HSIC(Y, S) | λ = 1600, σ = 1 | 69.48 | 15.10 | 1.23 ± 0.19 | 67.20 | 16.50 | 2.4 |
| HSIC(Y, S) | **λ = 3200, σ = 1 (rule's pick)** | 67.78 | **11.00** | **0.57 ± 0.15** | 65.79 | 12.42 | 1.3 |
| HSIC(Y, S) | λ = 6400, σ = 1 | 64.79 (fails gate) | 8.94 | 0.38 ± 0.13 | 63.18 | 9.53 | 1.0 |
| FairSplit | Table 11 (paper's pick) | 68.83 | 25.84 | 2.11 ± 0.94 | 67.13 | 25.76 | 4.7 |
| FairSplit | **σ = 1 (rule's pick)** | 68.01 | **15.89** | **1.07 ± 0.50** | 66.23 | 16.35 | 2.4 |
| AdvDebias | λ = 1 (paper's and rule's pick) | 70.35 | 23.14 | 13.55 ± 3.17 | 68.43 | 25.90 | 19.9 |

Using the lowest validation ABCC instead of ΔDP (the choice most favourable to each method on the claimed metric) selects the same configurations. On seeds 5 to 9 (AP gate 66.75): HSIC λ = 3200 gives 0.50 ± 0.18, HSIC λ = 1600 gives 1.14 ± 0.35, FairSplit σ = 1 gives 1.32 ± 0.44.

HSIC λ = 3200 only just clears the AP gate on seeds 0 to 4 (67.78 vs 67.59). The conclusion does not hinge on that margin: λ = 1600 clears it with room (69.48) and still has a lower ABCC than FairSplit's selected configuration, on both seed sets.

### 3. How much of the ABCC gap is score spread (shipped configurations, seeds 0 to 4)

ABCC is the area between the groups' CDFs of predicted probabilities, which equals the 1-Wasserstein distance between them. Shrinking all scores towards their mean by a factor c shrinks ABCC by the same factor while leaving AP unchanged. We therefore also report two scale-free versions.

| Method | ABCC | ABCC after Platt recalibration | ABCC on pooled ranks | Score std | Score IQR |
|---|---|---|---|---|---|
| ERM | 18.0 ± 1.6 | 18.9 ± 2.8 | 30.0 ± 2.2 | 19.4 | 30.8 |
| AdvDebias | 13.5 ± 3.2 | 13.1 ± 3.9 | 22.9 ± 5.4 | 19.9 | 30.0 |
| HSIC(Y, S) | 6.7 ± 0.4 | 9.0 ± 1.2 | 16.5 ± 2.0 | 14.1 | 18.5 |
| FairSplit | 2.1 ± 0.9 | 7.1 ± 1.1 | 21.6 ± 4.6 | 4.7 | 3.4 |

Platt recalibration is a 1-D logistic regression on the logit of the score, fitted on the validation split of the same seed. Ranks are mid-ranks of the pooled test scores, scaled to (0, 1]. Seeds 5 to 9 give the same pattern (Platt: FairSplit 8.0, HSIC 9.6; ranks: 19.5 vs 17.7).

## Other observations (do not change the verdict)

* **The authors' diagnostic logging changes the training run.** `train.py` evaluates some splits at steps 0 and 1 for logging. Building a `DataLoader` iterator draws a seed from the torch RNG, even for an unshuffled loader, so these evaluations shift the minibatch order of the rest of training. Our first wrapper run switched the logging off and gave FairSplit 2.7 ± 1.6 instead of 2.1 ± 0.9 (the baselines moved by under 0.5). We fixed the wrapper to keep the logging as configured, after which it reproduces `train.py` bit for bit. The first run is kept as a failed run in the logs. It also shows that FairSplit's ABCC on COMPAS is sensitive to minibatch order at this sample size; the smallest group (Female-Young) has about 80 test examples.
* **ΔDP of FairSplit differs from the paper:** 25.8 ± 9.9 (seeds 0 to 4) and 16.0 ± 4.8 (seeds 5 to 9) against 16.8 ± 3.6. ΔDP is not part of the claim.
* **Δπ.** The paper's Table 3 gives Δπ = 26.6 for COMPAS. From the full filtered sample we get 24.9 (Male-Young 60.0% vs Female-Older 35.1% recidivism); per training split it ranges from 22.5 to 28.4. We could not trace the paper's value. It is not part of the claim.
* **HSIC(Y, S) on tabular data** passes the raw group index (0 to 3) to the Gaussian kernel rather than a one-hot vector (`src/methods/hsic_ys.py`), so the four groups are encoded on a line. This is still a valid independence penalty, and it is what the paper's baseline numbers come from; we did not change it.
* Runs are deterministic on CPU: the same seed gives bit-identical results across processes. The authors ran on a GPU, which explains the remaining differences from the paper's FairSplit numbers.

## Scope

* Only the COMPAS column of Table 3 is in the claim. Adult, CelebA-A, UTKFace-AR and the foundation-model experiments were not run.
* The paper does not list its search grids, so we cannot say which λ values for HSIC it tried. Our point is that its own stated rule, applied to a range that brackets its selected value, selects an HSIC configuration with lower ABCC than FairSplit.
* FairSplit's wider search varied one hyperparameter at a time. A joint grid over all five might find a FairSplit configuration with lower ABCC; under the same rule, the HSIC result would then have to be compared again.

## Environment

* Code: [shkabrii/fairsplit](https://github.com/shkabrii/fairsplit) at `77ba88b64cc3f5dbd4e35afc078d12d8aa4215d0` (pinned on the claim card), environment from the authors' `uv.lock` (copied in [`env/`](env/)): Python 3.12, torch 2.9.1, scikit-learn 1.8.0, numpy 1.26.4.
* Data: [propublica/compas-analysis](https://github.com/propublica/compas-analysis) at `bafff5da3f2e45eca6c2d5055faad269defd135a`, `compas-scores-two-years.csv`, SHA-256 `c451db85…0cc7d`.
* Hardware: Linux, 4 vCPU, 15 GB RAM, no GPU.

## Agent trace

The full Claude Code session that produced this reproduction (and the four other submitted ones) is published, redacted for personal data, at [makarios19/repro-neurips2026-agent-trace](https://huggingface.co/datasets/makarios19/repro-neurips2026-agent-trace). FairSplit is part 2 of `session_main.jsonl`. Agent: Claude Code. The participant chose the paper and approved each step; all runs were done by the agent in its CPU sandbox.

## Logs

Every run is logged, including the failed one:

* [`logs/00_data_sha256.log`](logs/00_data_sha256.log): data identity.
* [`logs/01_official_train.log`](logs/01_official_train.log): authors' `train.py`, 4 configs × 5 seeds.
* [`logs/02a_predictions_FAILED_logging_disabled.log`](logs/02a_predictions_FAILED_logging_disabled.log), [`logs/02a_independent_on_logging_disabled_run.log`](logs/02a_independent_on_logging_disabled_run.log), [`logs/03a_sweep_STOPPED_logging_disabled.log`](logs/03a_sweep_STOPPED_logging_disabled.log): our first wrapper run, which switched off the authors' diagnostic logging and therefore changed the minibatch order (see above). The sweep started with it was stopped after two runs.
* [`logs/02_predictions_main.log`](logs/02_predictions_main.log): fixed wrapper, bit-identical to step 1.
* [`logs/03_predictions_sweep.log`](logs/03_predictions_sweep.log), [`logs/07_predictions_extra.log`](logs/07_predictions_extra.log): selection-rule sweeps.
* [`logs/04_predictions_seeds5-9.log`](logs/04_predictions_seeds5-9.log), [`logs/08_predictions_check_seeds5-9.log`](logs/08_predictions_check_seeds5-9.log): seeds 5 to 9.
* [`logs/05_independent_seeds0-4.log`](logs/05_independent_seeds0-4.log), [`logs/06_independent_seeds5-9.log`](logs/06_independent_seeds5-9.log): independent analysis.

Results: [`results/official/`](results/official/) (the authors' per-seed JSON files), [`results/analysis_seeds0-4/`](results/analysis_seeds0-4/) and [`results/analysis_seeds5-9/`](results/analysis_seeds5-9/) (report and sweep tables), [`results/predictions/`](results/predictions/) (every model's validation and test predictions, so the analysis can be rerun without training).

## Re-running

```bash
./run_all.sh
```

Needs `git` and [`uv`](https://docs.astral.sh/uv/); CPU only, about 1.5 hours on 4 cores, about 7 GB of disk for the authors' locked environment (it pulls the CUDA build of torch). It clones the code and the data at the pinned commits, checks the data hash, runs the authors' pipeline, checks that our wrapper reproduces it exactly, runs the sweeps and the extra seeds, and runs the independent analysis. Everything lands in `./rerun/`. To rerun only the analysis from the saved predictions:

```bash
python independent_analysis.py --csv compas-scores-two-years.csv --preds results/predictions/seeds0-4 --out analysis
```
