# NeurIPS 2026 reproductions (ML Intern reproduction hackathon)

Independent reproductions of claims from the [NeurIPS 2026 claim list](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers).

| Paper | Claim | Status |
|---|---|---|
| [2606.13221](https://arxiv.org/abs/2606.13221) Soft-Elo: conformal Elo estimation for LLM evaluation | Soft targets lower held-out Elo MAE for all 8 judges (39–73%) | **Verified** ([details](2606.13221-softelo/README.md)) |
| [2604.28031](https://arxiv.org/abs/2604.28031) DriftBench: constraint adherence in multi-turn LLM ideation | Iterative pressure lowers adherence 3.77 → 3.45 and raises complexity 0.16 → 1.65 | **Verified** from released runs ([details](2604.28031-driftbench/README.md)) |
| [2605.04971](https://arxiv.org/abs/2605.04971) Geometric continuity in deep networks | Projection-specific adjacent-layer continuity in Llama-3.1-8B | **Verified** ([details](2605.04971-geometric-continuity/README.md)) |
| [2603.13285](https://arxiv.org/abs/2603.13285) Brittlebench: LLM robustness to prompt perturbations | AugLy typos lower 0-shot accuracy of Qwen3-4B/8B by 7–9 points | **Inconclusive**: released code gives 2.9–3.0 points, not on every benchmark; paper protocol not released ([details](2603.13285-brittlebench/README.md)) |
| [2610.39031](https://arxiv.org/abs/2610.39031) FairSplit: fair classification by splitting the embedding | On COMPAS (4 intersectional groups), FairSplit's ABCC 1.2 is below HSIC(Y, S) 6.7, AdvDebias 13.9 and ERM 17.9 | **Falsified**: Table 3 reproduces with the shipped configs, but the paper's own selection rule on a wider λ search picks an HSIC baseline with lower ABCC (0.57 vs 1.07) ([details](2610.39031-fairsplit/README.md)) |

### Extra (not submitted)

| Paper | Claim | Status |
|---|---|---|
| [2605.10442](https://arxiv.org/abs/2605.10442) StereoTales: stereotype discovery in LLM stories | A "do not rely on stereotypes" instruction yields fewer associations than no instruction (327 vs 393, McNemar p = 8e-6) | **Verified** from released stories; Table 7 reproduced exactly ([details](2605.10442-stereotales/README.md)) |

Each folder holds the script that runs the experiment end to end, the exact environment, the paper's numbers next to ours, the full logs (failed runs included) and the verdict.

The agent used is Claude Code. The agent trace (the full session, redacted for personal data) is at [makarios19/repro-neurips2026-agent-trace](https://huggingface.co/datasets/makarios19/repro-neurips2026-agent-trace).
