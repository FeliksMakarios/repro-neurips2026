"""Collect the authors' pipeline outputs (reproduce.py --suite main) into one table.

Usage: python summarize_official.py <outputs/main> <dest dir>
Copies each judge's summary.csv, heldout_models.csv and validation.json, and writes
official_summary.csv + official_summary.md with MAE and Spearman rho for Hard and Soft Elo.
"""
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

PAPER = {"DeepSeek-V3.2": (63.4, 17.1), "Gemma4-26B-A4B": (55.9, 15.7), "Qwen3.5-27B": (46.0, 13.6),
         "GPT-OSS-120B": (47.4, 14.4), "Gemma4-E4B": (48.2, 21.0), "Llama-3.3-70B": (43.9, 24.5),
         "GPT-OSS-20B": (34.5, 19.8), "Qwen3-32B": (27.5, 16.7)}

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)
rows = []
for d in sorted((src / "lmarena100k" / "main").iterdir()):
    val = json.loads((d / "validation.json").read_text())
    s = pd.read_csv(d / "summary.csv").set_index("method")
    judge = val["judge"]
    out = dst / d.name
    out.mkdir(exist_ok=True)
    for f in ("summary.csv", "heldout_models.csv", "validation.json", "run_config.json"):
        if (d / f).exists():
            shutil.copy(d / f, out / f)
    hard, soft = s.loc["hard"], s.loc["temperature_mle"]
    rows.append({"judge": judge, "passed_vs_author_reference": val["passed"],
                 "max_abs_difference": max(c["max_abs_difference"] for c in val["checks"]),
                 "beta_mean": soft.get("temperature_fit_mean"), "mae_hard": hard["mae"], "mae_soft": soft["mae"],
                 "paper_mae_hard": PAPER[judge][0], "paper_mae_soft": PAPER[judge][1],
                 "reduction_pct": 100 * (1 - soft["mae"] / hard["mae"]),
                 "delta_rho": soft["spearman_rho"] - hard["spearman_rho"],
                 "seconds": round(val["elapsed_seconds"], 1)})
t = pd.DataFrame(rows).sort_values("reduction_pct", ascending=False)
t.to_csv(dst / "official_summary.csv", index=False)
lines = ["| Judge | Matches authors' saved results | Max abs diff | Hard MAE (ours / paper) | Soft MAE (ours / paper) | Reduction | Δρ |",
         "|---|---|---|---|---|---|---|"]
for r in t.itertuples():
    lines.append(f"| {r.judge} | {'yes' if r.passed_vs_author_reference else 'NO'} | {r.max_abs_difference:.1e} | "
                 f"{r.mae_hard:.1f} / {r.paper_mae_hard} | {r.mae_soft:.1f} / {r.paper_mae_soft} | "
                 f"{r.reduction_pct:.0f}% | {r.delta_rho:+.3f} |")
lines.append(f"| **Mean** | {t.passed_vs_author_reference.sum()}/{len(t)} | | **{t.mae_hard.mean():.2f} / 45.9** | "
             f"**{t.mae_soft.mean():.2f} / 17.9** | {t.reduction_pct.min():.0f}–{t.reduction_pct.max():.0f}% | "
             f"max \\|Δρ\\| {t.delta_rho.abs().max():.3f} |")
(dst / "official_summary.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
