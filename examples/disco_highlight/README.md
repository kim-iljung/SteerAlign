# DISCO Highlight Example

This example is taken from the saved highlight montage case `HS90A/3B24`.

- Target: `HS90A`
- Query ligand: `3B24_ChI.sdf`
- Template ligand: `4YKY_ChI.sdf`
- Template protein: `4YKY_PRO.pdb`
- Reference evaluation from the original run: Vina-selected Top-1 RMSD was about `1.33 A` for `bio5_default`, seed 1.

Run from the repository root:

```bash
python steeralign_single.py \
  --query examples/disco_highlight/query_3B24_ChI.sdf \
  --reference examples/disco_highlight/template_4YKY_ChI.sdf \
  --receptor examples/disco_highlight/template_4YKY_PRO.pdb \
  --ground-truth examples/disco_highlight/query_3B24_ChI.sdf \
  --checkpoint checkpoints/steeralign_1370.pt \
  --num-samples 20 \
  --out-dir aligned_output/hs90a_3b24
```

Or run the wrapper script:

```bash
./run_example.sh
```

Open the generated poses:

```bash
pymol aligned_output/hs90a_3b24/view_alignment.pml
```
