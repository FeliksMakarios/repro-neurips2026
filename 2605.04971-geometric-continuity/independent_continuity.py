"""Independent re-implementation of projection-specific geometric continuity (arXiv 2605.04971).

Written from the paper text only (Sec. 3, Eq. 1; Sec. 5.2; Table 2). It does not import the
authors' `continuity` package. For each projection type P in {Q, K, V, O, Gate, Up, Down} and each
of the 32 decoder layers l, take the weight W_P^(l) as stored in the checkpoint (PyTorch
nn.Linear layout, shape [out, in]) and its SVD W = U S V^T. v_1 (first right singular vector) lives
in the input space, u_1 (first left singular vector) in the output space. Continuity is

    Continuity(x) = 1/(L-1) * sum_{l=1}^{L-1} |cos(x^(l), x^(l+1))|,   x in {v_1, u_1}

over the 31 adjacent-layer pairs. The leading singular pair is computed in float64 with ARPACK
Lanczos (scipy) for every layer, and cross-checked against a full LAPACK SVD (numpy) on the first,
middle and last layer of each projection. We also report the spectral gap sigma_1/sigma_2: when it is close to 1 the leading
singular vector is ill-determined and its continuity is not meaningful.

Usage: python independent_continuity.py <checkpoint dir with *.safetensors> <out.json>
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from scipy.sparse.linalg import svds

PROJ = {"Q": "self_attn.q_proj", "K": "self_attn.k_proj", "V": "self_attn.v_proj", "O": "self_attn.o_proj",
        "Gate": "mlp.gate_proj", "Up": "mlp.up_proj", "Down": "mlp.down_proj"}
# Paper (Table 2 / README of the pinned code release, 3 decimals).
PAPER = {"v1": {"Q": .817, "K": .771, "V": .133, "O": .012, "Gate": .800, "Up": .611, "Down": .005},
         "u1": {"Q": .024, "K": .025, "V": .024, "O": .892, "Gate": .571, "Up": .007, "Down": .697}}


def tensor_index(ckpt: Path) -> dict[str, Path]:
    idx = {}
    for f in sorted(ckpt.glob("*.safetensors")):
        with safe_open(str(f), framework="pt") as h:
            for k in h.keys():
                idx[k] = f
    return idx


def load(idx: dict[str, Path], name: str) -> np.ndarray:
    with safe_open(str(idx[name]), framework="pt") as h:
        return h.get_tensor(name).to(torch.float64).numpy()


def top_pair_lanczos(W: np.ndarray):
    u, s, vt = svds(W, k=2, which="LM", random_state=0, tol=0)
    order = np.argsort(s)[::-1]
    return u[:, order[0]], vt[order[0]], s[order[0]], s[order[1]]


def top_pair_full(W: np.ndarray):
    u, s, vt = np.linalg.svd(W, full_matrices=False)
    return u[:, 0], vt[0], s[0], s[1]


def continuity(vecs: list[np.ndarray]) -> tuple[float, list[float]]:
    cos = [abs(float(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))) for a, b in zip(vecs[:-1], vecs[1:])]
    return float(np.mean(cos)), cos


def main():
    ckpt, out = Path(sys.argv[1]), Path(sys.argv[2])
    cfg = json.loads((ckpt / "config.json").read_text())
    n_layers = cfg["num_hidden_layers"]
    idx = tensor_index(ckpt)
    report = {"checkpoint": str(ckpt), "num_hidden_layers": n_layers, "projections": {}}
    for p, suffix in PROJ.items():
        t0 = time.time()
        U, V, gaps, maxdiff = [], [], [], 0.0
        for layer in range(n_layers):
            W = load(idx, f"model.layers.{layer}.{suffix}.weight")
            u, v, s1, s2 = top_pair_lanczos(W)
            if layer in (0, n_layers // 2, n_layers - 1):  # full SVD is slow on CPU; spot-check 3 layers
                uf, vf, s1f, _ = top_pair_full(W)
                # Same leading pair up to sign from both algorithms.
                maxdiff = max(maxdiff, 1 - abs(float(u @ uf)), 1 - abs(float(v @ vf)), abs(s1 - s1f) / s1f)
            U.append(u)
            V.append(v)
            gaps.append(float(s1 / s2))
        cv, cos_v = continuity(V)
        cu, cos_u = continuity(U)
        report["projections"][p] = {
            "shape": list(W.shape), "v1": cv, "u1": cu, "paper_v1": PAPER["v1"][p], "paper_u1": PAPER["u1"][p],
            "adjacent_cos_v1": cos_v, "adjacent_cos_u1": cos_u,
            "sigma1_over_sigma2_min": min(gaps), "sigma1_over_sigma2_median": float(np.median(gaps)),
            "lanczos_vs_full_svd_max_discrepancy": maxdiff, "seconds": round(time.time() - t0, 1)}
        print(f"{p:<5} shape {tuple(W.shape)}  v1 {cv:.3f} (paper {PAPER['v1'][p]:.3f})  "
              f"u1 {cu:.3f} (paper {PAPER['u1'][p]:.3f})  min gap {min(gaps):.3f}  "
              f"algo diff {maxdiff:.1e}  {time.time() - t0:.0f}s", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
