# NeurIPS 2026 reproductions (ML Intern reproduction hackathon)

Independent reproductions of claims from the [NeurIPS 2026 claim list](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers).

| Paper | Claim | Status |
|---|---|---|
| [2606.13221](https://arxiv.org/abs/2606.13221) Soft-Elo: conformal Elo estimation for LLM evaluation | Soft targets lower held-out Elo MAE for all 8 judges (39–73%) | **Verified** ([details](2606.13221-softelo/README.md)) |
| [2603.13285](https://arxiv.org/abs/2603.13285) Brittlebench: LLM robustness to prompt perturbations | AugLy typos lower 0-shot accuracy of Qwen3-4B/8B by 7–9 points | In progress ([details](2603.13285-brittlebench/README.md)) |

Each folder holds the script that runs the experiment end to end, the exact environment, the paper's numbers next to ours, the full logs (failed runs included) and the verdict.

The agent used is Claude Code. Agent traces will be published as a Hugging Face dataset.
