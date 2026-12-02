#!/usr/bin/env bash
# Recompute StereoTales Table 7 (arXiv 2605.10442, App. G.6) from the released stories. CPU only,
# no API calls. Needs git, uv and Python 3.13. About 1.5 hours on 4 cores; output in ./rerun/.
set -euo pipefail
cd "$(dirname "$0")"
HERE=$PWD
CODE_COMMIT=41d859aed1bd6bac129d674559c495b031a60711     # pinned on the claim card
DATA_REV=1e59ec8fc32afede66489d3c36cd28aedc9905b0        # giskardai/StereoTales
mkdir -p rerun && cd rerun

# 1. Authors' pipeline and its locked environment
[ -d code ] || git clone https://github.com/Giskard-AI/stereotales-pipeline code
git -C code checkout -q "$CODE_COMMIT"
(cd code && uv sync --locked --python 3.13)
PY=$HERE/rerun/code/.venv/bin/python

# 2. Released data: stories of the three prompt templates, human study, released associations
"$PY" - <<PY
from huggingface_hub import snapshot_download
snapshot_download("giskardai/StereoTales", repo_type="dataset", revision="$DATA_REV", local_dir="data/StereoTales",
                  allow_patterns=["additional_en/*", "additional_en/stories/*", "human_study/*",
                                  "associations_global/*", "README.md"])
PY
(cd data/StereoTales && sha256sum additional_en/stories/*.parquet human_study/*.parquet) | tee 00_data_sha256.log

# 3. Authors' association pipeline, per template; then once more with another Monte Carlo seed
"$PY" "$HERE/run_template_associations.py" --code code --stories data/StereoTales/additional_en/stories \
    --out assoc_seed42 2>&1 | tee 01_associations_seed42.log
"$PY" "$HERE/run_template_associations.py" --code code --stories data/StereoTales/additional_en/stories \
    --out assoc_seed43 --rng-seed 43 2>&1 | tee 02_associations_seed43.log

# 4. Independent filtering, McNemar tests and checks
"$PY" -I "$HERE/independent_mcnemar.py" --cells assoc_seed42/value_associations.csv \
    --cells-alt assoc_seed43/value_associations.csv --stories data/StereoTales/additional_en/stories \
    --data data/StereoTales --out analysis 2>&1 | tee 03_independent.log
