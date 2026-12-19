# DISCO example · HS90A/3B24

The example uses the 3B24 query ligand and the 4YKY template ligand and protein. Run `./run_example.sh` from the repository root, or use the equivalent command below.

```bash
python steeralign_single.py \
  --query examples/disco_highlight/query_3B24_ChI.sdf \
  --reference examples/disco_highlight/template_4YKY_ChI.sdf \
  --receptor examples/disco_highlight/template_4YKY_PRO.pdb \
  --ground-truth examples/disco_highlight/query_3B24_ChI.sdf \
  --checkpoint checkpoints/steeralign_250.pt \
  --num-samples 20 --seed 1 \
  --out-dir aligned_output/hs90a_3b24
```

The same query file serves two purposes. Sampling uses its molecular graph with a zero conformer. After VinaSF selects the lowest-energy pose, the runner reads the crystal coordinates to report symmetry-aware heavy-atom RMSD in the receptor frame with RDKit `CalcRMS`. No ligand fitting is applied.

A CPU run with PyTorch 2.2.1 and RDKit 2024.09.4 selected pose 9 of 20 and gave 1.397 Å RMSD for that pose. This single example can vary with the platform and numerical backend.

```bash
(cd aligned_output/hs90a_3b24 && pymol view_alignment.pml)
```
