#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXAMPLE_DIR="$REPO_ROOT/examples/disco_highlight"
CHECKPOINT="${1:-${CHECKPOINT:-$REPO_ROOT/checkpoints/steeralign_250.pt}}"

# Prefer the matching development checkouts when they are next to SteerAlign.
if [[ -f "$REPO_ROOT/../UFF_PyTorch/uff_torch/se3_torsion_vina.py" &&
      -f "$REPO_ROOT/../VinaSF_PyTorch/vinasf_torch/model.py" ]]; then
  export PYTHONPATH="$REPO_ROOT/../UFF_PyTorch:$REPO_ROOT/../VinaSF_PyTorch${PYTHONPATH:+:$PYTHONPATH}"
fi

python "$REPO_ROOT/steeralign_single.py" \
  --query "$EXAMPLE_DIR/query_3B24_ChI.sdf" \
  --reference "$EXAMPLE_DIR/template_4YKY_ChI.sdf" \
  --receptor "$EXAMPLE_DIR/template_4YKY_PRO.pdb" \
  --ground-truth "$EXAMPLE_DIR/query_3B24_ChI.sdf" \
  --checkpoint "$CHECKPOINT" \
  --guidance-order "${GUIDANCE_ORDER:-vina_tani_uff}" \
  --num-samples "${NUM_SAMPLES:-20}" \
  --out-dir "${OUT_DIR:-$REPO_ROOT/aligned_output/hs90a_3b24}"
