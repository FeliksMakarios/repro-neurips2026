"""Independent analysis of the FairSplit COMPAS claim (arXiv 2610.39031, Table 3).

Reads the raw ProPublica CSV and the predictions saved by run_predictions.py. Uses only numpy and
pandas; does not import the authors' code. It

  1. rebuilds the COMPAS sample from the raw CSV and checks it against the paper's Table 7,
  2. recomputes AP, Delta-DP and ABCC from the saved predictions with its own implementations
     (ABCC as the exact area between the two empirical CDFs, no grid) and compares them with the
     values the authors' metric code produced for the same predictions,
  3. applies the claim card's falsification test to the shipped configurations,
  4. applies the paper's selection rule (val AP >= 95% of ERM's, lowest val Delta-DP) to a sweep
     around each method's selected hyperparameters, and also the rule that favours each method
     most on the claimed metric (lowest val ABCC),
  5. checks how much of the ABCC gap is due to the spread of the predicted probabilities,
     with two scale-free variants: ABCC after Platt recalibration on the validation split, and
     ABCC of pooled ranks.

Usage: python independent_analysis.py --csv <compas-scores-two-years.csv> --preds <dir> --out <dir>
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

PAPER = {  # Table 3, COMPAS columns: ABCC, AP (test), mean +- std over 5 seeds
    "erm": dict(abcc=(17.9, 1.8), ap=(69.1, 2.4), dp=(35.2, 3.3)),
    "advdebias": dict(abcc=(13.9, 3.1), ap=(68.4, 2.1), dp=(26.4, 7.7)),
    "hsic_ys": dict(abcc=(6.7, 0.7), ap=(67.9, 2.3), dp=(20.5, 3.1)),
    "fairsplit": dict(abcc=(1.2, 0.4), ap=(66.8, 2.4), dp=(16.8, 3.6)),
}
NAMES = {"erm": "ERM", "advdebias": "AdvDebias", "hsic_ys": "HSIC(Y,S)", "fairsplit": "FairSplit"}


# ---------------------------------------------------------------- data

def compas_sample(csv):
    """Standard ProPublica filter, African-American and Caucasian only (Appendix F.1)."""
    df = pd.read_csv(csv)
    keep = (df.days_b_screening_arrest.between(-30, 30) & (df.is_recid != -1)
            & (df.c_charge_degree != "O") & (df.score_text != "N/A")
            & df.race.isin(["African-American", "Caucasian"]))
    df = df[keep]
    female = df.sex.eq("Female")
    young = df.age.le(25)
    group = np.select([~female & ~young, ~female & young, female & ~young, female & young],
                      ["Male-Older", "Male-Young", "Female-Older", "Female-Young"])
    y = df.two_year_recid.to_numpy()
    out = {"n": int(len(df)), "target_dist": [round(100 * np.mean(y == 0), 1), round(100 * np.mean(y == 1), 1)]}
    out["group_dist"] = {g: round(100 * np.mean(group == g), 1)
                         for g in ["Male-Older", "Male-Young", "Female-Older", "Female-Young"]}
    rates = {g: np.mean(y[group == g]) for g in out["group_dist"]}
    out["base_rate"] = {g: round(100 * r, 1) for g, r in rates.items()}
    out["delta_pi"] = round(100 * (max(rates.values()) - min(rates.values())), 1)
    return out


# ---------------------------------------------------------------- metrics (own implementations)

def area_between_ecdfs(a, b):
    """Exact integral of |F_a - F_b| over the real line (= 1-Wasserstein distance)."""
    a, b = np.sort(a), np.sort(b)
    pts = np.sort(np.concatenate([a, b]))
    fa = np.searchsorted(a, pts[:-1], side="right") / len(a)
    fb = np.searchsorted(b, pts[:-1], side="right") / len(b)
    return float(np.sum(np.abs(fa - fb) * np.diff(pts)))


def max_over_pairs(f, p, s):
    groups = np.unique(s)
    return max(f(p[s == g], p[s == h]) for i, g in enumerate(groups) for h in groups[i + 1:])


def abcc(p, s):
    return 100 * max_over_pairs(area_between_ecdfs, p, s)


def delta_dp(p, s):
    return 100 * max_over_pairs(lambda a, b: abs(np.mean(a > 0.5) - np.mean(b > 0.5)), p, s)


def average_precision(p, y):
    """Step-wise AP: sum over distinct thresholds of (recall gain) x precision."""
    order = np.argsort(-p, kind="mergesort")
    p, y = p[order], y[order]
    last = np.r_[np.diff(p) != 0, True]  # last index of each block of tied scores
    tp = np.cumsum(y)[last]
    k = (np.arange(len(y)) + 1)[last]
    recall, precision = tp / y.sum(), tp / k
    return 100 * float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def platt(p_val, y_val, p_test):
    """Recalibrate with a 1-D logistic regression on logit(p), fitted on validation (Newton)."""
    z = lambda q: np.log(np.clip(q, 1e-7, 1 - 1e-7) / (1 - np.clip(q, 1e-7, 1 - 1e-7)))
    X = np.c_[z(p_val), np.ones_like(p_val)]
    w = np.zeros(2)
    for _ in range(100):
        q = 1 / (1 + np.exp(-X @ w))
        g = X.T @ (q - y_val)
        H = X.T @ (X * (q * (1 - q))[:, None]) + 1e-9 * np.eye(2)
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-10:
            break
    return 1 / (1 + np.exp(-(np.c_[z(p_test), np.ones_like(p_test)] @ w)))


def ranks(p):
    """Pooled mid-ranks scaled to (0, 1]: a monotone, scale-free transform of the scores."""
    return pd.Series(p).rank(method="average").to_numpy() / len(p)


def evaluate(f):
    z = np.load(f)
    val_p, val_y, val_s = z["val_p"], z["val_y"].astype(int), z["val_s"].astype(int)
    p, y, s = z["test_p"], z["test_y"].astype(int), z["test_s"].astype(int)
    off = json.loads(str(z["official"]))
    r = dict(
        val_ap=average_precision(val_p, val_y), val_dp=delta_dp(val_p, val_s), val_abcc=abcc(val_p, val_s),
        ap=average_precision(p, y), dp=delta_dp(p, s), abcc=abcc(p, s),
        abcc_platt=abcc(platt(val_p, val_y, p), s), abcc_rank=abcc(ranks(p), s),
        score_std=100 * float(np.std(p)),
        score_iqr=100 * float(np.subtract(*np.percentile(p, [75, 25]))),
    )
    r["diff_vs_official"] = max(abs(r["ap"] - off["test"]["ap"]), abs(r["dp"] - off["test"]["dp"]),
                                abs(r["abcc"] - off["test"]["abcc"]), abs(r["val_ap"] - off["val"]["ap"]),
                                abs(r["val_dp"] - off["val"]["dp"]))
    return r


def aggregate(rows):
    keys = [k for k in rows[0] if isinstance(rows[0][k], float)]
    # np.std with ddof=0, as the authors' scripts/summarize.py
    return {k: (float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows]))) for k in keys} | {"n": len(rows)}


def load_runs(preds, method, tag):
    files = sorted(glob.glob(os.path.join(preds, method, tag, "seed*.npz")))
    return [evaluate(f) for f in files]


def fmt(ms, d=1):
    return f"{ms[0]:.{d}f} ± {ms[1]:.{d}f}"


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    report = {}

    print("== 1. Data (paper Table 7: n=5,278; target 53.0/47.0; groups 58.8/21.7/14.6/5.0; delta_pi 26.6)")
    data = compas_sample(a.csv)
    report["data"] = data
    print(json.dumps(data))

    print("\n== 2-3. Shipped configurations, 5 seeds, test split")
    main_runs = {m: load_runs(a.preds, m, "default") for m in PAPER}
    agg = {m: aggregate(rows) for m, rows in main_runs.items() if rows}
    report["main"] = agg
    worst = max(r["diff_vs_official"] for rows in main_runs.values() for r in rows)
    print(f"max |own metric - authors' metric| on identical predictions: {worst:.2e} (percentage points)")
    hdr = f"{'method':11s} {'n':>2s} {'ABCC ours':>13s} {'paper':>11s} {'AP ours':>13s} {'paper':>11s} {'dDP ours':>13s} {'paper':>11s} {'val AP':>8s}"
    print(hdr)
    for m, g in agg.items():
        pp = PAPER[m]
        print(f"{NAMES[m]:11s} {g['n']:2d} {fmt(g['abcc']):>13s} {fmt(pp['abcc']):>11s} {fmt(g['ap']):>13s} "
              f"{fmt(pp['ap']):>11s} {fmt(g['dp']):>13s} {fmt(pp['dp']):>11s} {g['val_ap'][0]:8.2f}")

    gate = 0.95 * agg["erm"]["val_ap"][0]
    fs, hs = agg["fairsplit"], agg["hsic_ys"]
    gap = hs["abcc"][0] - fs["abcc"][0]
    checks = {
        "gap_hsic_minus_fairsplit_abcc": gap,
        "gap_at_least_2_points": bool(gap >= 2.0),
        "gap_larger_than_each_seed_std": bool(gap > max(fs["abcc"][1], hs["abcc"][1])),
        "fairsplit_val_ap_meets_95pct_of_erm": bool(fs["val_ap"][0] >= gate),
        "all_val_ap_meet_gate": {m: bool(g["val_ap"][0] >= gate) for m, g in agg.items()},
        "gate_95pct_erm_val_ap": gate,
        "fairsplit_abcc_below_advdebias_and_erm": bool(fs["abcc"][0] < agg["advdebias"]["abcc"][0]
                                                       and fs["abcc"][0] < agg["erm"]["abcc"][0]),
    }
    report["falsification_test"] = checks
    print("\nFalsification test (claim card):", json.dumps(checks, indent=1))

    print("\n== 5. Scale check on the shipped configurations (test split)")
    print(f"{'method':11s} {'ABCC':>12s} {'ABCC Platt':>12s} {'ABCC rank':>12s} {'score std':>11s} {'score IQR':>11s}")
    for m, g in agg.items():
        print(f"{NAMES[m]:11s} {fmt(g['abcc']):>12s} {fmt(g['abcc_platt']):>12s} {fmt(g['abcc_rank']):>12s} "
              f"{fmt(g['score_std']):>11s} {fmt(g['score_iqr']):>11s}")

    sweep_dirs = sorted(d for d in glob.glob(os.path.join(a.preds, "*", "*")) if os.path.basename(d) != "default")
    if sweep_dirs:
        print("\n== 4. Selection rule on the sweep (val AP >= 95% of ERM's val AP)")
        rows = []
        for d in sweep_dirs:
            m, t = d.split(os.sep)[-2:]
            runs = load_runs(a.preds, m, t)
            if len(runs) < 5:
                continue
            g = aggregate(runs)
            rows.append(dict(method=m, config=t, passes=g["val_ap"][0] >= gate,
                             **{k: g[k][0] for k in ("val_ap", "val_dp", "val_abcc", "ap", "dp", "abcc",
                                                     "abcc_platt", "abcc_rank", "score_std")},
                             abcc_std=g["abcc"][1]))
        sw = pd.DataFrame(rows)
        sw.to_csv(os.path.join(a.out, "sweep.csv"), index=False)
        with pd.option_context("display.width", 200, "display.max_rows", 200):
            print(sw.round(2).to_string(index=False))
        sel = {}
        for m, grp in sw.groupby("method"):
            ok = grp[grp.passes]
            if ok.empty:
                continue
            by_dp, by_abcc = ok.loc[ok.val_dp.idxmin()], ok.loc[ok.val_abcc.idxmin()]
            sel[m] = {"rule_lowest_val_dDP": dict(by_dp), "rule_lowest_val_ABCC": dict(by_abcc)}
            print(f"{NAMES[m]:11s} paper rule -> {by_dp.config:14s} test ABCC {by_dp.abcc:5.2f} (std {by_dp.abcc_std:.2f}) | "
                  f"best-for-baseline rule -> {by_abcc.config:14s} test ABCC {by_abcc.abcc:5.2f} (std {by_abcc.abcc_std:.2f})")
        report["sweep_selection"] = {m: {r: {k: (v.item() if hasattr(v, "item") else v) for k, v in x.items()}
                                         for r, x in d.items()} for m, d in sel.items()}

    json.dump(report, open(os.path.join(a.out, "report.json"), "w"), indent=2, default=float)
    print(f"\nwrote {a.out}/report.json")


if __name__ == "__main__":
    main()
