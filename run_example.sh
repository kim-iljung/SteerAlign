#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXAMPLE_DIR="$REPO_ROOT/examples/disco_highlight"
CHECKPOINT="${1:-${CHECKPOINT:-$REPO_ROOT/checkpoints/steeralign_1370.pt}}"

python "$REPO_ROOT/steeralign_single.py" \
  --query "$EXAMPLE_DIR/query_3B24_ChI.sdf" \
  --reference "$EXAMPLE_DIR/template_4YKY_ChI.sdf" \
  --receptor "$EXAMPLE_DIR/template_4YKY_PRO.pdb" \
  --ground-truth "$EXAMPLE_DIR/query_3B24_ChI.sdf" \
  --checkpoint "$CHECKPOINT" \
  --num-samples "${NUM_SAMPLES:-20}" \
  --out-dir "${OUT_DIR:-$REPO_ROOT/aligned_output/hs90a_3b24}"
