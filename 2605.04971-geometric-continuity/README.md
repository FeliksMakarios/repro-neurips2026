---
title: Repro 2605.04971 Geometric Continuity
emoji: 🧲
colorFrom: purple
colorTo: green
sdk: static
pinned: false
license: mit
short_description: Projection-specific continuity in Llama-3.1-8B (verified)
tags:
  - ml-intern
  - reproducibility
  - reproduction
  - neurips-2026
  - arxiv-2605.04971
---

# Reproduction: Geometric Continuity (arXiv 2605.04971, NeurIPS 2026)

**Paper:** *Why Geometric Continuity Emerges in Deep Neural Networks: Residual Connections and Rotational Symmetry Breaking* (Kyungwon Jeong, Won-Gi Paeng, Honggyo Suh).
**Claim reproduced** (from the hackathon claim list):

> Frozen Llama-3.1-8B weights show projection-specific adjacent-layer continuity: Q/K/Gate/Up align mainly in input space, O/Down in output space, while V has low continuity in both spaces.

Paper values (Table 2 and the pinned code README), mean |cos| of the leading singular vectors over the 31 adjacent-layer pairs: v₁ (input space) Q .817, K .771, V .133, O .012, Gate .800, Up .611, Down .005; u₁ (output space) Q .024, K .025, V .024, O .892, Gate .571, Up .007, Down .697.

## Verdict: VERIFIED

An independent re-implementation written from the paper's definition reproduces all 14 numbers to the third decimal on the exact checkpoint the claim card pins, using a different algorithm from the authors'. The authors' own script, run on the same checkpoint, gives the same 14 values; the two agree to within 3.3e-16.

| | Q | K | V | O | Gate | Up | Down |
|---|---|---|---|---|---|---|---|
| v₁ ours | **.817** | **.771** | .133 | .012 | **.800** | **.611** | .005 |
| v₁ paper | .817 | .771 | .133 | .012 | .800 | .611 | .005 |
| u₁ ours | .024 | .025 | .024 | **.892** | .571 | .007 | **.697** |
| u₁ paper | .024 | .025 | .024 | .892 | .571 | .007 | .697 |

The pattern in the claim holds: Q, K, Gate and Up are continuous in input space; O and Down in output space; V is low in both. As the claim card notes, Gate's output-space continuity (.571) is a partial exception to a strict "input space only" reading; it is reproduced too.

## What was run

| Step | What | Result |
|---|---|---|
| 0 | Checkpoint identity: SHA-256 of the four safetensors shards of `meta-llama/Llama-3.1-8B` at `d04e592bb4f6aa9cfee91e2e20afa771667e1d4b` vs. the Hub's LFS hashes | 4/4 match ([log](logs/00_checkpoint_sha256.log)) |
| 1 | Independent re-implementation ([`independent_continuity.py`](independent_continuity.py)) | 14/14 values match to 3 decimals ([log](logs/02_independent.log)) |
| 2 | Authors' `scripts/analyze_llm.py` at the pinned commit `24f8a18` | 14/14 values identical to the paper and to step 1 (max difference 3.3e-16); OV composite .268 / .797 as in their README ([log](logs/03_official_analyze_llm.log), [output](results/official/Llama-3.1-8B.json)) |

### Independent re-implementation

Written from Sec. 3 (Eq. 1) and Sec. 5.2 of the paper; it does not import the authors' `continuity` package. For each projection and each of the 32 layers, it takes the weight as stored in the checkpoint (PyTorch `nn.Linear` layout, `[out, in]`), computes the leading singular pair in float64, and averages |cos| between adjacent layers.

* **Different algorithm from the authors.** We use ARPACK Lanczos (`scipy.sparse.linalg.svds`) for every layer and cross-check against a full LAPACK SVD (`numpy.linalg.svd`) on the first, middle and last layer of each projection; the two agree to within 1.5e-15. The authors take the top eigenvector of the smaller Gram matrix (`torch.linalg.eigh`). Agreement of the two routes rules out a numerical artefact of either.
* Runtime: 16 minutes on 4 vCPUs (the authors' script: 54 minutes on the same machine; their README says about 10 minutes with 16 threads).

### An observation about V (does not change the verdict)

We also logged the spectral gap σ₁/σ₂ of every weight matrix. The leading singular vector is only well-defined when σ₁ is clearly larger than σ₂.

| | Q | K | V | O | Gate | Up | Down |
|---|---|---|---|---|---|---|---|
| median σ₁/σ₂ over layers | 1.89 | 1.52 | **1.03** | 1.44 | 2.03 | 1.16 | 1.20 |
| min σ₁/σ₂ over layers | 1.39 | 1.10 | 1.01 | 1.04 | 1.23 | 1.03 | 1.01 |

For V the top two singular values are nearly equal in most layers (median ratio 1.03), so v₁ and u₁ of V are close to arbitrary within a nearly degenerate subspace. Low continuity of the leading vector is then expected regardless of any layer-to-layer structure. The paper attributes V's low continuity to the absence of a nonlinearity on V's coordinates; the near-degenerate spectrum is a second, simpler explanation that the leading-vector metric cannot separate from the first. A subspace-based measure (e.g. principal angles between the top-k singular subspaces of adjacent layers) would be needed to tell them apart. We did not run one.

## Scope

* The claim is about one frozen checkpoint, so there is no seed variation to reproduce. The paper's other results (toy MLP ablations of Table 1, the small trained transformer, other pretrained models) are outside this claim and were not run.
* Environment: the authors' `requirements.txt` is unpinned. We used the exact versions in [`env/requirements.txt`](env/requirements.txt) (torch 2.7.1, numpy 2.2.6, scipy 1.15.3, safetensors 0.6.2) on Linux, 4 vCPUs, 15 GB RAM, no GPU.

## Agent trace

The full Claude Code session that produced this reproduction (and the three others from the same session) is published, redacted for personal data, at [makarios19/repro-neurips2026-agent-trace](https://huggingface.co/datasets/makarios19/repro-neurips2026-agent-trace). Agent: Claude Code; the participant ran the GPU jobs and the uploads and approved each step.

## Logs

* [`logs/00_checkpoint_sha256.log`](logs/00_checkpoint_sha256.log): checkpoint identity.
* [`logs/02_independent.log`](logs/02_independent.log): independent run.
* [`logs/03_official_analyze_llm.log`](logs/03_official_analyze_llm.log): authors' script.

The first download attempt failed immediately because of a mistake in our command (`--include "*.safetensors" "*.json"`, where the second pattern was taken as a file name); it wrote no data and was rerun with one `--include` per pattern. Its log was overwritten by the rerun.

## Re-running

```bash
./run_all.sh
```

Needs `git`, [`uv`](https://docs.astral.sh/uv/), about 16 GB of disk, and a Hugging Face token with access to `meta-llama/Llama-3.1-8B` (accept the license on the model page, then `hf auth login`). It downloads the pinned checkpoint, checks its SHA-256 against the Hub, and runs the independent script and the authors' script. CPU only. Everything lands in `./rerun/`.
