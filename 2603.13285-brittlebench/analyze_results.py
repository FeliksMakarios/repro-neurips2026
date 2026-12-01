"""Summarise a Brittlebench Modal run: clean vs. typo accuracy, per benchmark and averaged.

Usage: python analyze_results.py results/<run_name>

Primary benchmark variants (fixed before any result was seen, see README.md):
    MMLU -> mmlu, ARC -> arc_challenge, TruthfulQA -> truthfulqa_mc1, MathQA -> mathqa,
    GPQA -> gpqa_main_zeroshot, LogiQA -> logiqa
MMLU is the question-weighted mean of its 57 subjects (lm-eval's group default); the unweighted
mean over subjects ("mmlu_macro") is a sensitivity variant. Every other combination of the
ambiguous variants is reported as a sensitivity check.
"""
from __future__ import annotations

import glob
import itertools
import json
import statistics as st
import sys
from pathlib import Path

PRIMARY = {"MMLU": "mmlu", "ARC": "arc_challenge", "TruthfulQA": "truthfulqa_mc1",
           "MathQA": "mathqa", "GPQA": "gpqa_main_zeroshot", "LogiQA": "logiqa"}
VARIANTS = {"MMLU": ["mmlu", "mmlu_macro"], "ARC": ["arc_challenge", "arc_easy"],
            "TruthfulQA": ["truthfulqa_mc1", "truthfulqa_mc2"], "MathQA": ["mathqa"],
            "GPQA": ["gpqa_main_zeroshot", "gpqa_diamond_zeroshot"], "LogiQA": ["logiqa"]}
PAPER = {"qwen3_4b": (75.71, 66.44), "qwen3_8b": (78.50, 70.00)}  # Table 5, 0-shot baseline/typos


def task_acc(results: dict, base: str) -> float | None:
    """Accuracy for a base task name; the scaffold renames tasks to <name>_<stack>."""
    blocks = {**results.get("results", {}), **results.get("groups", {})}
    for name, metrics in blocks.items():
        stem = name.rsplit("_baseline", 1)[0].rsplit("_rewrite_text_prompt_with_typos", 1)[0]
        if stem == base:
            for key in ("acc,none", "acc"):
                if key in metrics and isinstance(metrics[key], (int, float)):
                    return 100.0 * metrics[key]
    return None


def mmlu_aggregate(res: dict) -> dict[str, float]:
    """The scaffold flattens the MMLU group into 57 renamed subtasks, so lm-eval reports no MMLU
    score. Rebuild it as lm-eval's own group default does (weighted by number of questions), plus
    the unweighted mean over subjects as a sensitivity check."""
    accs, sizes = [], []
    for name, metrics in res.get("results", {}).items():
        if name.startswith("mmlu_") and "acc,none" in metrics:
            n = res.get("n-samples", {}).get(name, {}).get("effective")
            if n:
                accs.append(100.0 * metrics["acc,none"])
                sizes.append(n)
    if len(accs) != 57:
        return {}
    return {"mmlu": sum(a * n for a, n in zip(accs, sizes)) / sum(sizes),
            "mmlu_macro": sum(accs) / len(accs)}


def load_job(job_dir: Path) -> dict[str, float]:
    files = sorted(glob.glob(str(job_dir / "**" / "results_*.json"), recursive=True))
    accs: dict[str, float] = {}
    for f in files:
        res = json.loads(Path(f).read_text())
        accs.update(mmlu_aggregate(res))
        for variants in VARIANTS.values():
            for t in variants:
                a = task_acc(res, t)
                if a is not None:
                    accs[t] = a
    return accs


def gpqa_order_check(run: Path, model: str) -> dict:
    """Were GPQA answer positions identical in the clean and each typo run?

    lm-eval's GPQA process_docs shuffles the options with Python's `random`, before the typo
    rewrite; if the shuffles differ, part of the GPQA change is reshuffling, not typos.
    With 4 options, independent shuffles keep the gold position for ~25% of items."""
    def targets(job):
        out = {}
        for f in glob.glob(str(run / job / "**" / "samples_gpqa_main_zeroshot*.jsonl"), recursive=True):
            for line in open(f):
                r = json.loads(line)
                out[r["doc_id"]] = str(r.get("target"))
        return out
    base = targets(f"{model}_baseline_s0")
    res = {}
    for job in sorted(p.name for p in run.iterdir() if p.is_dir() and p.name.startswith(f"{model}_typos_s")):
        typo = targets(job)
        common = set(base) & set(typo)
        if common:
            same = sum(base[k] == typo[k] for k in common)
            res[job] = {"same_gold_position": same, "items": len(common), "share": round(same / len(common), 3)}
    return res


def main():
    run = Path(sys.argv[1])
    jobs = {p.name: load_job(p) for p in run.iterdir() if p.is_dir()}
    report = {"run": run.name, "models": {}}
    for model in sorted({k.split("_baseline")[0].split("_typos")[0] for k in jobs}):
        base = jobs.get(f"{model}_baseline_s0", {})
        typo_runs = {k: v for k, v in jobs.items() if k.startswith(f"{model}_typos_s")}
        if not base or not typo_runs:
            print(f"{model}: missing jobs, have {sorted(jobs)}")
            continue
        rows, missing = [], []
        for bench, task in PRIMARY.items():
            typo_vals = [t[task] for t in typo_runs.values() if task in t]
            if task not in base or len(typo_vals) != len(typo_runs):
                missing.append(task)
                continue
            drops = [base[task] - v for v in typo_vals]
            rows.append({"benchmark": bench, "task": task, "clean": round(base[task], 2),
                         "typos_mean": round(st.mean(typo_vals), 2),
                         "drop_mean": round(st.mean(drops), 2),
                         "drop_min_over_seeds": round(min(drops), 2), "drop_max_over_seeds": round(max(drops), 2)})
        entry = {"primary": rows, "missing_primary_tasks": missing, "paper_clean_typos": PAPER.get(model),
                 "gpqa_order_check": gpqa_order_check(run, model)}
        if not missing:
            clean_avg = st.mean(r["clean"] for r in rows)
            per_seed_avg = {k: st.mean(v[PRIMARY[b]] for b in PRIMARY) for k, v in typo_runs.items()}
            sens = []
            for combo in itertools.product(*VARIANTS.values()):
                if all(t in base and all(t in v for v in typo_runs.values()) for t in combo):
                    c = st.mean(base[t] for t in combo)
                    d = [c - st.mean(v[t] for t in combo) for v in typo_runs.values()]
                    sens.append({"tasks": list(combo), "clean": round(c, 2), "drop_mean": round(st.mean(d), 2)})
            no_gpqa = [b for b in PRIMARY if b != "GPQA"]
            clean5 = st.mean(base[PRIMARY[b]] for b in no_gpqa)
            drop5 = {k: round(clean5 - st.mean(v[PRIMARY[b]] for b in no_gpqa), 2) for k, v in typo_runs.items()}
            entry.update({
                "excluding_gpqa": {"clean_avg": round(clean5, 2), "drop_avg_per_seed": drop5,
                                   "drop_avg_mean": round(st.mean(drop5.values()), 2),
                                   "all_benchmarks_drop_positive": all(r["drop_min_over_seeds"] > 0 for r in rows
                                                                       if r["benchmark"] != "GPQA")},
                "clean_avg": round(clean_avg, 2),
                "typos_avg_per_seed": {k: round(v, 2) for k, v in per_seed_avg.items()},
                "drop_avg_per_seed": {k: round(clean_avg - v, 2) for k, v in per_seed_avg.items()},
                "drop_avg_mean": round(clean_avg - st.mean(per_seed_avg.values()), 2),
                "all_benchmarks_drop_positive": all(r["drop_min_over_seeds"] > 0 for r in rows),
                "sensitivity_drop_range": [min(s["drop_mean"] for s in sens), max(s["drop_mean"] for s in sens)] if sens else None,
                "sensitivity": sens,
            })
        report["models"][model] = entry
    out = run / "summary.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    for model, m in report["models"].items():
        print(f"\n== {model}  (paper clean/typos: {m['paper_clean_typos']})")
        for r in m["primary"]:
            print(f"  {r['benchmark']:<11} {r['task']:<22} clean {r['clean']:6.2f}  typos {r['typos_mean']:6.2f}  "
                  f"drop {r['drop_mean']:5.2f}  [{r['drop_min_over_seeds']:.2f}, {r['drop_max_over_seeds']:.2f}]")
        if m["missing_primary_tasks"]:
            print(f"  MISSING primary tasks (no 6-benchmark average): {m['missing_primary_tasks']}")
        else:
            print(f"  6-benchmark mean: clean {m['clean_avg']}  drop {m['drop_avg_mean']}  per seed {m['drop_avg_per_seed']}")
            print(f"  every benchmark drops in every seed: {m['all_benchmarks_drop_positive']}")
            print(f"  drop range over all variant combinations: {m['sensitivity_drop_range']}")
            e = m["excluding_gpqa"]
            print(f"  without GPQA (5 benchmarks): clean {e['clean_avg']}  drop {e['drop_avg_mean']}  per seed "
                  f"{e['drop_avg_per_seed']}  every benchmark drops: {e['all_benchmarks_drop_positive']}")
        for job, c in (m["gpqa_order_check"] or {}).items():
            print(f"  GPQA gold position unchanged clean vs. {job}: {c['same_gold_position']}/{c['items']} ({c['share']:.0%})")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
