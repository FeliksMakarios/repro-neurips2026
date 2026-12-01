#!/usr/bin/env bash
# Geometric continuity (arXiv 2605.04971) reproduction on Llama-3.1-8B, end to end. CPU only.
# Needs: git, uv, a Hugging Face token with access to meta-llama/Llama-3.1-8B (accept the license
# on its model page, then `hf auth login`), ~16 GB of disk. Writes everything under ./rerun/.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$HERE/rerun"
MODEL_REV=d04e592bb4f6aa9cfee91e2e20afa771667e1d4b       # pinned on the claim card
CODE_COMMIT=24f8a18ff4415a7683f8feff8bbdca2cc64e5b4d      # pinned on the claim card
mkdir -p "$OUT"

# 1. Environment (exact versions in env/requirements.txt).
uv venv -q -p 3.12 "$OUT/.venv"
VIRTUAL_ENV="$OUT/.venv" uv pip install -q -r "$HERE/env/requirements.txt"
PY="$OUT/.venv/bin/python"

# 2. Checkpoint at the pinned revision, and its identity: SHA-256 of every shard vs. the Hub's LFS hash.
"$OUT/.venv/bin/hf" download meta-llama/Llama-3.1-8B --revision "$MODEL_REV" \
    --include "*.safetensors" --include "config.json" --local-dir "$OUT/Llama-3.1-8B"
curl -sS "https://huggingface.co/api/models/meta-llama/Llama-3.1-8B/tree/$MODEL_REV" \
  -H "Authorization: Bearer $("$OUT/.venv/bin/hf" auth token 2>/dev/null || cat ~/.cache/huggingface/token)" \
  | "$PY" -c "
import hashlib, json, sys
for e in json.load(sys.stdin):
    if not e['path'].endswith('.safetensors'): continue
    h = hashlib.sha256()
    with open('$OUT/Llama-3.1-8B/' + e['path'], 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
    print(e['path'], 'MATCH' if h.hexdigest() == e['lfs']['oid'] else 'MISMATCH')
" | tee "$OUT/00_checkpoint_sha256.log"

# 3. Independent re-implementation (does not import the authors' package).
"$PY" "$HERE/independent_continuity.py" "$OUT/Llama-3.1-8B" "$OUT/independent/continuity.json" \
    2>&1 | tee "$OUT/02_independent.log"

# 4. Authors' script at the pinned commit.
[ -d "$OUT/geometric-continuity" ] || git clone https://github.com/smallhours19/geometric-continuity "$OUT/geometric-continuity"
git -C "$OUT/geometric-continuity" checkout -q "$CODE_COMMIT"
(cd "$OUT/geometric-continuity" && "$PY" scripts/analyze_llm.py --model "$OUT/Llama-3.1-8B" \
    --name Llama-3.1-8B --threads "$(nproc 2>/dev/null || sysctl -n hw.ncpu)" --out "$OUT/official") \
    2>&1 | tee "$OUT/03_official_analyze_llm.log"
echo "done: $OUT"
