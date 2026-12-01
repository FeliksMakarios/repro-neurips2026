#!/usr/bin/env bash
# DriftBench (arXiv 2604.28031) reproduction, end to end. CPU only, no API calls, ~10 minutes.
# Needs: git, git-lfs, uv (https://docs.astral.sh/uv/), Python 3.13. Writes everything under ./rerun/.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$HERE/rerun"
CODE_COMMIT=95d01d9f3b8aa75040553bb800c84a22d674ea71      # pinned on the claim card
DATA_COMMIT=7f794354f62af86078f73f7332f64283fce3f0d3      # tag camera-ready of driftbench/DriftBench
mkdir -p "$OUT"

# 1. Authors' code and their pinned environment (copy in env/requirements-lock.txt).
[ -d "$OUT/driftbench" ] || git clone https://github.com/kruthof/driftbench "$OUT/driftbench"
git -C "$OUT/driftbench" checkout -q "$CODE_COMMIT"
cd "$OUT/driftbench"
uv venv -q -p 3.13 .venv
VIRTUAL_ENV=.venv uv pip install -q -r requirements-lock.txt
VIRTUAL_ENV=.venv uv pip install -q -e . --no-deps

# 2. Dataset at the camera-ready commit. The authors' fetch (snapshot_download of ~19,000 files)
#    hits Hugging Face's rate limit (HTTP 429) without a generous token, so we use git, which
#    needs only a handful of requests, and then let their script skip its own download.
[ -d "$OUT/DriftBench-data" ] || git clone https://huggingface.co/datasets/driftbench/DriftBench "$OUT/DriftBench-data"
git -C "$OUT/DriftBench-data" checkout -q "$DATA_COMMIT"
git -C "$OUT/DriftBench-data" lfs pull
rm -rf drift_bench/data/hf_cache && mkdir -p drift_bench/data/hf_cache
(cd "$OUT/DriftBench-data" && tar cf - --exclude=.git --exclude=.gitattributes .) | (cd drift_bench/data/hf_cache && tar xf -)

# 3. Authors' reproduction: regenerate every table, figure and macro and check them against
#    the release's MANIFEST.txt.
LITELLM_LOCAL_MODEL_COST_MAP=True bash scripts/reproduce.sh --hf --no-fetch 2>&1 | tee "$OUT/01_official_reproduce.log"

# 4. Independent recomputation of the claim from the raw judge files (standard library only).
python3 "$HERE/independent_claim.py" "$OUT/DriftBench-data" "$OUT/independent_claim.json" 2>&1 | tee "$OUT/02_independent.log"
echo "done: $OUT"
