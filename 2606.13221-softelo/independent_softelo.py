"""Independent re-implementation of the Soft-Elo vs. Hard-Elo held-out evaluation.

Written from the paper text only (Sec. 3.1 Eq. 1, Sec. 5.1 Eqs. 5-6, Appendix A.7-A.8
Algorithm 1). It does NOT import the authors' numerical code; it only reads the released
annotation parquet files of the kbora/SoftElo dataset.

Protocol (per judge, LMArena 100K, rows with paper_valid == True):
  for each held-out model m:
    B_-m  = battles not involving m (anchor battles), T_m = battles involving m
    beta*_m = MLE of P(A beats B) = sigmoid(beta * s) on human non-tie battles in B_-m  (Eq. 6)
    Hard:  anchors = BT-MLE on B_-m with judge hard labels, then theta_m on T_m with anchors fixed
    Soft:  same two steps with soft targets sigmoid(beta*_m * s) on all rows               (Eq. 5)
    Human: same two steps with human labels y* in {0, .5, 1}
    err_m = Elo_judge(m) - Elo_human(m),  Elo = 1500 + 400/ln(10) * theta
  report MAE = mean |err_m| and Spearman rho between judge and human held-out Elo.

The objective is Eq. 1: maximise sum_b [y log s(d) + (1-y) log(1-s(d))] - lambda ||theta||^2,
lambda = 0.01, with a tie (y = 0.5) entering as y = 0.5 (equivalent to two half-weight rows).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, log_expit
from scipy.stats import spearmanr

ELO_SCALE = 400.0 / math.log(10.0)
JUDGE_FILES = {
    "DeepSeek-V3.2": "annotations_deepseek_v3_2.parquet",
    "Gemma4-26B-A4B": "annotations_gemma4_26b_a4b.parquet",
    "Qwen3.5-27B": "annotations_qwen3_5_27b.parquet",
    "GPT-OSS-120B": "annotations_gpt_oss_120b.parquet",
    "Gemma4-E4B": "annotations_gemma4_e4b.parquet",
    "Llama-3.3-70B": "annotations_llama_3_3_70b.parquet",
    "GPT-OSS-20B": "annotations_gpt_oss_20b.parquet",
    "Qwen3-32B": "annotations_qwen3_32b.parquet",
}
# Table 2 of the paper (beta*, Hard MAE, Soft MAE, delta rho).
PAPER_TABLE2 = {
    "DeepSeek-V3.2": (0.36, 63.4, 17.1, +0.003),
    "Gemma4-26B-A4B": (0.54, 55.9, 15.7, -0.011),
    "Qwen3.5-27B": (0.60, 46.0, 13.6, +0.003),
    "GPT-OSS-120B": (0.58, 47.4, 14.4, -0.002),
    "Gemma4-E4B": (0.38, 48.2, 21.0, +0.012),
    "Llama-3.3-70B": (0.41, 43.9, 24.5, +0.004),
    "GPT-OSS-20B": (0.46, 34.5, 19.8, +0.009),
    "Qwen3-32B": (0.50, 27.5, 16.7, +0.005),
}


def mean_score(cell) -> float:
    d = json.loads(cell) if isinstance(cell, str) else cell
    return float(np.mean(list(d.values())))


def collapse(p: np.ndarray) -> np.ndarray:
    """Convert a released preference to the target 'A beats B'.

    The release encodes 0 = A wins, 1 = B wins, 0.5 = tie (dataset README), with .25/.75 marking
    order-unstable verdicts, which the paper records as ties (Appendix A.7). We return 1 - p so
    that 1 = A wins, matching s(x) = s(x, A) - s(x, B) > 0 favouring A (Eq. 5)."""
    out = p.astype(float).copy()
    out[np.abs(out - 0.5) <= 0.26] = 0.5
    return 1.0 - out


def load_judge(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df = df[df.paper_valid].copy()
    df["s"] = df.scores_a.map(mean_score) - df.scores_b.map(mean_score)
    df["y_judge"] = collapse(df.judge_pref.to_numpy())
    df["y_human"] = collapse(df.human_pref.to_numpy())
    return df.reset_index(drop=True)


def bt_fit(i: np.ndarray, j: np.ndarray, y: np.ndarray, n: int, lam: float) -> np.ndarray:
    """Regularised BT MLE (Eq. 1) over n strengths."""

    def f(theta):
        d = theta[i] - theta[j]
        ll = y * log_expit(d) + (1 - y) * log_expit(-d)
        g_d = y - expit(d)  # d ll / d d
        grad = np.bincount(i, g_d, n) - np.bincount(j, g_d, n)
        return -(ll.sum() - lam * theta @ theta), -(grad - 2 * lam * theta)

    res = minimize(f, np.zeros(n), jac=True, method="L-BFGS-B", options={"maxiter": 10000, "gtol": 1e-10})
    return res.x


def fit_heldout(theta_anchor: np.ndarray, opp: np.ndarray, sign: np.ndarray, y: np.ndarray, lam: float) -> float:
    """theta_m on T_m with anchors fixed. sign=+1 if m is model_a, -1 if m is model_b.

    y is the target for 'A beats B'; convert to 'm wins'."""
    y_m = np.where(sign > 0, y, 1 - y)

    def nll(t):
        d = t - theta_anchor[opp]
        return -(np.sum(y_m * log_expit(d) + (1 - y_m) * log_expit(-d)) - lam * t * t)

    return float(minimize_scalar(nll, bounds=(-20, 20), method="bounded", options={"xatol": 1e-10}).x)


def fit_beta(s: np.ndarray, y: np.ndarray) -> float:
    """Eq. 6: MLE of beta for P(A beats B) = sigmoid(beta * s) on human non-tie rows."""

    def nll(b):
        z = b * s
        return -np.sum(y * log_expit(z) + (1 - y) * log_expit(-z))

    return float(minimize_scalar(nll, bounds=(1e-6, 50), method="bounded", options={"xatol": 1e-10}).x)


def evaluate_judge(df: pd.DataFrame, lam: float, judge_tie_policy: str = "soft") -> tuple[pd.DataFrame, dict]:
    models = np.array(sorted(set(df.model_a) | set(df.model_b)))
    idx = {m: k for k, m in enumerate(models)}
    a = df.model_a.map(idx).to_numpy()
    b = df.model_b.map(idx).to_numpy()
    s, yj, yh = df.s.to_numpy(), df.y_judge.to_numpy(), df.y_human.to_numpy()
    rows = []
    for m in models:
        k = idx[m]
        hold = (a == k) | (b == k)
        anc = ~hold
        # Re-index anchors 0..n-2 (model k removed).
        remap = np.full(len(models), -1)
        remap[np.arange(len(models)) != k] = np.arange(len(models) - 1)
        ia, ib = remap[a[anc]], remap[b[anc]]
        opp_raw = np.where(a[hold] == k, b[hold], a[hold])
        opp = remap[opp_raw]
        sign = np.where(a[hold] == k, 1, -1)
        nontie = anc & (yh != 0.5)
        beta = fit_beta(s[nontie], yh[nontie])
        y_soft = expit(beta * s)
        if judge_tie_policy == "half":
            # Variant matching the released code (soft_tie_strategy="half"): battles the judge
            # itself calls a tie keep target 0.5 instead of sigmoid(beta * s). The paper text
            # (Sec. 5.1) says the soft target is applied to all battles "including near-ties".
            y_soft = np.where(yj == 0.5, 0.5, y_soft)
        out = {"model": m, "beta": beta, "n_anchor": int(anc.sum()), "n_heldout": int(hold.sum())}
        for name, y in (("human", yh), ("hard", yj), ("soft", y_soft)):
            th = bt_fit(ia, ib, y[anc], len(models) - 1, lam)
            tm = fit_heldout(th, opp, sign, y[hold], lam)
            out[f"elo_{name}"] = 1500 + ELO_SCALE * tm
        rows.append(out)
    detail = pd.DataFrame(rows)
    summ = {"n_models": len(detail), "n_rows": len(df), "beta_mean": detail.beta.mean(), "beta_std": detail.beta.std(ddof=0)}
    for name in ("hard", "soft"):
        err = detail[f"elo_{name}"] - detail.elo_human
        summ[f"mae_{name}"] = float(err.abs().mean())
        summ[f"rho_{name}"] = float(spearmanr(detail[f"elo_{name}"], detail.elo_human).statistic)
    summ["mae_reduction_pct"] = 100 * (1 - summ["mae_soft"] / summ["mae_hard"])
    summ["delta_rho"] = summ["rho_soft"] - summ["rho_hard"]
    return detail, summ


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="Local snapshot of kbora/SoftElo")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lam", type=float, default=0.01)
    ap.add_argument("--judge-tie-policy", choices=["soft", "half"], default="soft",
                    help="soft = paper text (sigmoid target on every battle); half = released code (judge ties -> 0.5)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    summaries = []
    for judge, fname in JUDGE_FILES.items():
        t0 = time.monotonic()
        df = load_judge(args.data / "data" / "lmarena100k" / fname)
        detail, summ = evaluate_judge(df, args.lam, args.judge_tie_policy)
        detail.insert(0, "judge", judge)
        detail.to_csv(args.out / f"heldout_{fname.removeprefix('annotations_').removesuffix('.parquet')}.csv", index=False)
        pb, ph, ps, pdr = PAPER_TABLE2[judge]
        summ.update(judge=judge, paper_beta=pb, paper_mae_hard=ph, paper_mae_soft=ps, paper_delta_rho=pdr,
                    seconds=round(time.monotonic() - t0, 1))
        summaries.append(summ)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in summ.items()}), flush=True)
    tab = pd.DataFrame(summaries)
    cols = ["judge", "n_rows", "n_models", "beta_mean", "paper_beta", "mae_hard", "paper_mae_hard",
            "mae_soft", "paper_mae_soft", "mae_reduction_pct", "rho_hard", "rho_soft", "delta_rho", "paper_delta_rho", "seconds"]
    tab = tab[cols]
    tab.to_csv(args.out / "summary.csv", index=False)
    mean = {"mean_mae_hard": tab.mae_hard.mean(), "mean_mae_soft": tab.mae_soft.mean(),
            "paper_mean_mae_hard": 45.9, "paper_mean_mae_soft": 17.9,
            "min_reduction_pct": tab.mae_reduction_pct.min(), "max_reduction_pct": tab.mae_reduction_pct.max(),
            "max_abs_delta_rho": tab.delta_rho.abs().max(), "lambda": args.lam,
            "judge_tie_policy": args.judge_tie_policy}
    (args.out / "aggregate.json").write_text(json.dumps(mean, indent=2) + "\n")
    print(tab.round(3).to_string(index=False))
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in mean.items()}))


if __name__ == "__main__":
    main()
