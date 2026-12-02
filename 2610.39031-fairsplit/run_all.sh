#!/usr/bin/env bash
# Reproduce the FairSplit COMPAS claim (arXiv 2610.39031, Table 3) end to end. CPU only.
# Needs git and uv. About 1.5 hours on 4 CPU cores; everything lands in ./rerun/.
set -euo pipefail
cd "$(dirname "$0")"
HERE=$PWD
CODE_COMMIT=77ba88b64cc3f5dbd4e35afc078d12d8aa4215d0      # pinned on the claim card
DATA_COMMIT=bafff5da3f2e45eca6c2d5055faad269defd135a      # propublica/compas-analysis
DATA_SHA256=c451db85908b2f7fef1d83203bedf6b71ecda0d5af468d82ae62178f91d0cc7d
mkdir -p rerun && cd rerun

# 1. Authors' code and their locked environment (Python 3.12, torch 2.9.1)
[ -d code ] || git clone https://github.com/shkabrii/fairsplit code
git -C code checkout -q "$CODE_COMMIT"
(cd code && uv sync --locked)
PY=$HERE/rerun/code/.venv/bin/python

# 2. Data: ProPublica COMPAS, pinned commit, checked by SHA-256
[ -d compas-analysis ] || git clone https://github.com/propublica/compas-analysis
git -C compas-analysis checkout -q "$DATA_COMMIT"
echo "$DATA_SHA256  compas-analysis/compas-scores-two-years.csv" | sha256sum -c -
mkdir -p code/data/compas/raw
cp compas-analysis/compas-scores-two-years.csv code/data/compas/raw/

# 3. Authors' pipeline: the four COMPAS configs, 5 seeds each, then their summary script
(cd code && for m in erm advdebias hsic_ys fairsplit; do
   "$PY" train.py configs/compas/$m.yaml --out ../official_results; done
 "$PY" scripts/summarize.py ../official_results) 2>&1 | tee 01_official.log

# 4. Same runs through our wrapper, which saves the predictions (must equal step 3 exactly)
"$PY" "$HERE/run_predictions.py" main --code code --out preds 2>&1 | tee 02_predictions_main.log
"$PY" - <<'PY'
import glob, json, numpy as np
mx = 0.0
for f in sorted(glob.glob("preds/*/default/seed*.npz")):
    m, seed = f.split("/")[1], f[-5]
    a = json.loads(str(np.load(f)["official"]))
    b = json.load(open(f"official_results/compas/{m}/seed{seed}.json"))
    mx = max(mx, max(abs(a[s][k] - b[s][k]) for s in ("val", "test") for k in a[s]))
print("max difference between wrapper and train.py runs:", mx)
assert mx == 0.0
PY

# 5. Hyperparameter sweep (selection-rule check) and five extra seeds
"$PY" "$HERE/run_predictions.py" sweep --code code --out preds 2>&1 | tee 03_predictions_sweep.log
"$PY" "$HERE/run_predictions.py" main --code code --out preds_seeds5-9 --seeds 5 6 7 8 9 2>&1 | tee 04_predictions_seeds5-9.log
"$PY" "$HERE/run_predictions.py" extra --code code --out preds 2>&1 | tee 07_predictions_extra.log
"$PY" "$HERE/run_predictions.py" check --code code --out preds_seeds5-9 --seeds 5 6 7 8 9 2>&1 | tee 08_predictions_check_seeds5-9.log

# 6. Independent analysis (numpy + pandas only; does not import the authors' code)
CSV=code/data/compas/raw/compas-scores-two-years.csv
"$PY" -I "$HERE/independent_analysis.py" --csv $CSV --preds preds --out analysis_seeds0-4 2>&1 | tee 05_independent_seeds0-4.log
"$PY" -I "$HERE/independent_analysis.py" --csv $CSV --preds preds_seeds5-9 --out analysis_seeds5-9 2>&1 | tee 06_independent_seeds5-9.log
