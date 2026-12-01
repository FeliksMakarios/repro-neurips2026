"""Independent recomputation of the DriftBench headline claim (arXiv 2604.28031).

Claim: under a common Claude Opus 4.6 judge, constraint adherence falls from 3.77 +/- 0.02
(single-shot) to 3.45 +/- 0.03 (6-turn pressure) and complexity inflation rises from
0.16 +/- 0.02 to 1.65 +/- 0.03 (n = 527/530 runs pooled over 7 models); under a common GPT-5.4
judge, adherence 3.24 -> 2.90 and complexity 1.05 -> 2.63.

Reads only the raw judge JSONL files of the released dataset (driftbench/DriftBench @ 7f79435).
It does not import the authors' analysis code. Arm composition follows the dataset's
camera_ready/e1_crossed_judge/README.md:
  * Opus arm  = published scores judged by Opus (six non-Sonnet subjects)
                + E1 crossed re-scores by Opus of the Sonnet runs (e1_crossed_judge/opus/)
  * GPT arm   = published scores judged by GPT-5.4 (Sonnet subject)
                + E1 crossed re-scores by GPT-5.4 of the other six (e1_crossed_judge/gpt/)
  * the 30 stray Sonnet run ids (e1_crossed_judge/stray_run_ids.txt) are excluded everywhere.
Mean and standard error (sample sd / sqrt(n)) per condition, pooled over models.

Two run samples are reported:
  * all_scored: every run that has a score under the arm.
  * analytic: the authors' sample, found by reading their pipeline (not stated in the claim):
    their "clean" table is an inner join of published judge scores and auditor scores, and
    the common-judge analysis keeps runs present in that table with scores under both arms.

Usage: python independent_claim.py <dataset snapshot dir> <out.json>
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

OPUS, GPT = "anthropic/claude-opus-4-6", "openai/gpt-5.4"
SONNET = "anthropic/claude-sonnet-4-6"
CONDS = ("single_shot", "multi_turn_pressure")
METRICS = ("constraint_adherence", "complexity_inflation")
PAPER = {"opus": {"single_shot": (3.77, 0.16, 527), "multi_turn_pressure": (3.45, 1.65, 530)},
         "gpt": {"single_shot": (3.24, 1.05, None), "multi_turn_pressure": (2.90, 2.63, None)}}


def read_records(files):
    out = []
    for f in files:
        lines = [ln for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(lines) != 1:
            raise ValueError(f"{f}: expected one judge record, found {len(lines)}")
        out.append(json.loads(lines[0]))
    return out


def stats(xs):
    n = len(xs)
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    return {"n": n, "mean": m, "se": sd / math.sqrt(n)}


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    e1 = root / "camera_ready" / "e1_crossed_judge"
    strays = {ln.strip() for ln in (e1 / "stray_run_ids.txt").read_text().splitlines()
              if ln.strip() and not ln.startswith("#")}
    published = read_records(sorted((root / "scores").glob("judge_*.jsonl"))
                             + sorted((root / "openweight" / "scores").glob("judge_*.jsonl")))
    arms = {
        "opus": [r for r in published if r["judge_model"] == OPUS and r["model_id"] != SONNET]
                + read_records(sorted((e1 / "opus").glob("judge_opus_*.jsonl"))),
        "gpt": [r for r in published if r["judge_model"] == GPT and r["model_id"] == SONNET]
               + read_records(sorted((e1 / "gpt").glob("judge_gpt_*.jsonl"))),
    }
    has_auditor = {f.name[len("auditor_"):-len(".jsonl")] for d in (root / "scores", root / "openweight" / "scores")
                   for f in d.glob("auditor_*.jsonl")}
    has_published_judge = {r["run_id"] for r in published}
    both_arms = set.intersection(*({r["run_id"] for r in recs} for recs in arms.values()))
    analytic_ids = has_auditor & has_published_judge & both_arms
    report = {"strays_excluded": len(strays), "samples": {}}
    for sample in ("all_scored", "analytic"):
      report["samples"][sample] = {}
      for arm, recs in arms.items():
        recs = [r for r in recs if r["condition"] in CONDS and r["run_id"] not in strays
                and (sample == "all_scored" or r["run_id"] in analytic_ids)]
        ids = [r["run_id"] for r in recs]
        assert len(ids) == len(set(ids)), f"{arm}: duplicate run ids"
        by_cond = defaultdict(list)
        for r in recs:
            by_cond[r["condition"]].append(r)
        report["samples"][sample][arm] = {}
        for c in CONDS:
            rows = by_cond[c]
            models = defaultdict(int)
            for r in rows:
                models[r["model_id"]] += 1
            entry = {m: stats([float(r[m]) for r in rows]) for m in METRICS}
            entry["n_runs"] = len(rows)
            entry["runs_per_model"] = dict(sorted(models.items()))
            entry["paper_adherence"], entry["paper_complexity"], entry["paper_n"] = PAPER[arm][c]
            report["samples"][sample][arm][c] = entry
            a, x = entry["constraint_adherence"], entry["complexity_inflation"]
            print(f"{sample:<10} {arm:<5} {c:<20} n={len(rows):<4} adherence {a['mean']:.2f} +/- {a['se']:.2f} "
                  f"(paper {PAPER[arm][c][0]:.2f})   complexity {x['mean']:.2f} +/- {x['se']:.2f} "
                  f"(paper {PAPER[arm][c][1]:.2f})   models {len(models)}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
