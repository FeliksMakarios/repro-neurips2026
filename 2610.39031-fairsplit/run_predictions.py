"""Train COMPAS models with the authors' code and save every model's val/test predictions.

The training itself is the authors' (train.py and src/ at the pinned commit). This wrapper calls
their `train.run` in-process, with the same config merging as their `main()`, and captures the
predicted probabilities of the final model on the validation and test splits, so that
`independent_analysis.py` can recompute every metric without the authors' metric code.

Usage:
  python run_predictions.py main  --code rerun/code --out rerun/preds
  python run_predictions.py sweep --code rerun/code --out rerun/preds

`main` runs the four COMPAS configs the authors ship (the Table 10/11 hyperparameters).
`sweep` runs a grid around each fairness method's selected value, for the selection-rule check.
`extra` widens FairSplit's search (its other four hyperparameters) and adds HSIC lam=6400.
`check` runs the HSIC configurations favoured by the selection rule (use with --seeds 5 6 7 8 9).
"""
import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np

SEEDS = [0, 1, 2, 3, 4]

# The paper lists only the selected values (Table 10: AdvDebias lam=1, HSIC lam=200 sigma=1;
# Table 11: FairSplit rho_f=0.3), not its grids. These grids bracket each selected value.
SWEEP = {
    "hsic_ys": [dict(lam=l, sigma=s) for s in (1.0, 5.0) for l in (50, 100, 200, 400, 800, 1600, 3200)],
    "advdebias": [dict(lam=l) for l in (0.2, 0.5, 1.0, 2.0, 5.0, 10.0)],
    "fairsplit": [dict(rho_f=r) for r in (0.1, 0.2, 0.3, 0.5, 1.0)],
}

# Added after reading the sweep above, in which the paper's selection rule picks HSIC lam=3200:
# FairSplit's other four hyperparameters, one at a time around Table 11 (as in the paper's
# Sec. 4.5 sensitivity study), so that FairSplit gets a comparable search, and one larger HSIC lam.
EXTRA = {
    "fairsplit": ([dict(lambda_f=v) for v in (0.0025, 0.03, 0.1)]
                  + [dict(lambda_s=v) for v in (0.05, 0.5, 1.0)]
                  + [dict(rho_s=v) for v in (0.0, 0.05, 0.2)]
                  + [dict(sigma=v) for v in (1.0, 5.0)]),
    "hsic_ys": [dict(lam=6400, sigma=1.0)],
}
# Seeds 5-9 for the configurations that the selection rule picks on the wider search
# (FairSplit sigma=1 was added once the `extra` search had picked it).
CHECK = {"hsic_ys": [dict(lam=l, sigma=1.0) for l in (1600, 3200)], "fairsplit": [dict(sigma=1.0)]}


def tag(over):
    return "_".join(f"{k}{v:g}" for k, v in sorted(over.items())) or "default"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["main", "sweep", "extra", "check"])
    p.add_argument("--code", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    a = p.parse_args()

    code = os.path.abspath(a.code)
    sys.path.insert(0, code)
    import torch
    import yaml
    import train  # the authors' module
    from src.data import load

    state = {"sizes": {}, "captured": {}}

    def evaluate(method, loader, device):
        # Replaces train.evaluate: same metrics, but also keeps the predictions.
        out, _, y, s = train.predict(method, loader, device)
        split = state["sizes"].get(len(loader.dataset), "other")
        state["captured"][split] = (out.ravel(), y.ravel(), s.ravel())
        return {k: float(v) for k, v in train.metric_evaluation(y, out, s).items()}

    train.evaluate = evaluate

    if a.mode == "main":
        jobs = [(m, {}) for m in ("erm", "advdebias", "hsic_ys", "fairsplit")]
    else:
        grids = {"sweep": SWEEP, "extra": EXTRA, "check": CHECK}[a.mode]
        jobs = [(m, over) for m, grid in grids.items() for over in grid]

    for method, over in jobs:
        raw = yaml.safe_load(open(os.path.join(code, "configs", "compas", f"{method}.yaml")))
        cfg = dict(train.DEFAULTS)
        cfg.update(train.DATASETS[raw["dataset"]])
        cfg.update(raw)
        cfg.update(over)
        # cfg["log"] is kept as configured: the authors' step-0/1 diagnostic evaluation of the
        # shuffled train loader draws from the torch RNG, so skipping it changes the minibatch order
        # (our first attempt did, see logs/), and the run would no longer be the authors' run.
        cfg = SimpleNamespace(**cfg, data=os.path.join(code, "data"))
        out_dir = os.path.join(a.out, method, tag(over))
        os.makedirs(out_dir, exist_ok=True)
        for seed in a.seeds:
            f = os.path.join(out_dir, f"seed{seed}.npz")
            if os.path.exists(f):
                continue
            d = load(cfg, seed)
            state["sizes"] = {len(d["val"]): "val", len(d["test"]): "test"}
            assert len(state["sizes"]) == 2, "val and test have the same size; cannot tell them apart"
            state["captured"] = {}
            t = time.time()
            result = train.run(cfg, seed, "cpu")
            c = state["captured"]
            np.savez_compressed(
                f,
                val_p=c["val"][0], val_y=c["val"][1], val_s=c["val"][2],
                test_p=c["test"][0], test_y=c["test"][1], test_s=c["test"][2],
                official=json.dumps(result), config=json.dumps(vars(cfg)),
            )
            print(f"{method} {tag(over)} seed {seed} {time.time() - t:.0f}s | "
                  f"test ap={result['test']['ap']:.2f} abcc={result['test']['abcc']:.2f} "
                  f"dp={result['test']['dp']:.2f} | val ap={result['val']['ap']:.2f} "
                  f"dp={result['val']['dp']:.2f}", flush=True)
    print("torch", torch.__version__, "threads", torch.get_num_threads())


if __name__ == "__main__":
    main()
