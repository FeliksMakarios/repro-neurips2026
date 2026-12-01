#!/usr/bin/env bash
# Soft-Elo (arXiv 2606.13221) reproduction, end to end. CPU only, about 15 minutes on 4 cores.
# Needs: git, uv (https://docs.astral.sh/uv/). Writes everything under ./rerun/.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$HERE/rerun"
CODE_COMMIT=b4d34712a3931a85ec7a2929d6ce7c63d5b2dfcf
DATA_REVISION=6223cb4116d76a1bae376c0730df4d968d7172be
mkdir -p "$OUT"

# 1. Authors' code at the commit pinned on the claim card; environment from their uv.lock
#    (a copy is in env/).
[ -d "$OUT/SoftElo" ] || git clone https://github.com/kargibora/SoftElo.git "$OUT/SoftElo"
git -C "$OUT/SoftElo" checkout -q "$CODE_COMMIT"
cd "$OUT/SoftElo"
uv sync --project reproduction --locked --python 3.12
RUN="uv run --project reproduction"

# 2. Authors' unit tests.
$RUN python -m unittest discover -s reproduction/tests 2>&1 | tee "$OUT/00_tests.log"

# 3. Authors' pipeline: refit Hard/Soft Elo for all 8 judges and compare with their saved results.
#    Downloads the annotations (kbora/SoftElo @ DATA_REVISION) on first use.
$RUN python reproduce.py --suite main --jobs 4 --out "$OUT/official" 2>&1 | tee "$OUT/01_official_main.log"
$RUN python "$HERE/summarize_official.py" "$OUT/official" "$OUT/results_official"

# 4. Independent re-implementation (does not import the authors' code), both tie rules.
DATA="$($RUN python -c "from huggingface_hub import snapshot_download as s; print(s('kbora/SoftElo', repo_type='dataset', revision='$DATA_REVISION'))")"
$RUN python "$HERE/independent_softelo.py" --data "$DATA" --out "$OUT/results_independent_paper_text" 2>&1 | tee "$OUT/02_independent.log"
$RUN python "$HERE/independent_softelo.py" --data "$DATA" --out "$OUT/results_independent_code_tie_half" \
    --judge-tie-policy half 2>&1 | tee "$OUT/03_independent_tie_half.log"
echo "done: $OUT"
