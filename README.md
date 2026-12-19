# SteerAlign

SteerAlign generates flexible query ligand poses using a bound template ligand and its receptor pocket. This repository includes the inference and training code, trained weights, and one DISCO example. It runs independently of the research workspace and benchmark datasets.

## Quick start

```bash
conda env create -f environment.yml
conda activate steeralign
./run_example.sh
```

The example uses [HS90A/3B24](examples/disco_highlight/README.md), 20 poses, seed 1 and the raw epoch-250 checkpoint. The runner uses CUDA when available and falls back to CPU.

`environment.yml` installs [UFF_PyTorch](https://github.com/kim-iljung/UFF_PyTorch) and [VinaSF_PyTorch](https://github.com/kim-iljung/VinaSF_PyTorch) from Git. The sampler requires `uff_torch.optimizer`, `uff_torch.se3_torsion_vina` and `VinaSFTorch.score`.

For local development, keep the two repositories alongside SteerAlign. The example script automatically prefers these checkouts when present. To use them for direct Python commands, training and tests, run the following in the same shell from the SteerAlign directory.

```bash
export PYTHONPATH="$PWD/../UFF_PyTorch:$PWD/../VinaSF_PyTorch${PYTHONPATH:+:$PYTHONPATH}"
```

Results go to `aligned_output/hs90a_3b24/`. To inspect the selected pose in PyMOL, run the following from the repository root.

```bash
(cd aligned_output/hs90a_3b24 && pymol view_alignment.pml)
```

| Output | Contents |
| --- | --- |
| `selected.sdf` | The selected query pose in receptor coordinates |
| `steeralign_poses.sdf` | All poses in generation order with 1-based `Pose_ID` values |
| `receptor.pdb`, `reference.sdf` | Copies of the template protein and ligand |
| `view_alignment.pml` | PyMOL view of the selected and template poses. Use `enable steeralign_poses` to see the full ensemble. |

## Custom inference

```bash
python steeralign_single.py \
  --query path/to/query.sdf \
  --reference path/to/template_ligand.sdf \
  --receptor path/to/template_protein.pdb \
  --checkpoint checkpoints/steeralign_250.pt \
  --num-samples 20 \
  --out-dir aligned_output/custom_case
```

Use a template ligand and receptor in the same coordinate frame. The runner reads the query's molecular graph from the SDF, converts it to canonical SMILES, and starts from a zero conformer. Output atom order follows the SMILES. The pocket contains whole residues within 6 Å of the template by default.

For multiple samples, SteerAlign ranks the serialized poses by increasing VinaSF energy. The lowest energy wins, with ties resolved by the lowest `Pose_ID`. The SDF records `VinaSF_Energy` and `VinaSF_Rank`. With `--num-samples 1` the sole pose is selected directly. Setting both guidance scales to zero disables steering while retaining multi-pose ranking.

### Pocket-frame RMSD

Add `--ground-truth path/to/query_crystal_pose.sdf` to compare the predicted poses to the same query ligand in the **same receptor frame**. If the reference structures use different frames, first superpose the receptors and apply the corresponding transform to the crystal ligand.

After selection, the runner computes symmetry-aware heavy-atom RMSD in Å using [RDKit CalcRMS](https://www.rdkit.org/docs/source/rdkit.Chem.rdMolAlign.html#rdkit.Chem.rdMolAlign.CalcRMS) on the coordinates stored in the SDF. It preserves pose translation and orientation. A 5 Å translation of an otherwise identical pose gives 5 Å RMSD. The runner prints the selected pose's RMSD and records `RMSD_to_GroundTruth` on each comparable pose. Ground truth has no role in sampling or ranking.

## Model and checkpoint

The ligand-only denoiser uses intra-graph EGNN layers, query–template cross-attention and EGNN refinement. The epoch-250 model predicts clean coordinates (`x0`). Training used Min-SNR weighting with γ = 5 and self-conditioning on 50% of batches. The receptor enters during inference.

| Default inference setting | Value |
| --- | --- |
| Initial distribution | Gaussian |
| Sampler | 32 reverse steps, Heun correction, DDPM transition, FP32 |
| Inference self-conditioning | Off |
| Noise temperature | 0.5 |
| VinaSF update | SE(3) and torsions, scale 0.1, 8 inner steps |
| UFF update | Ligand Cartesian coordinates, fixed pocket, scale 0.01, 16 inner steps |

At each reverse step, the sampler applies VinaSF first and UFF second by default. To run UFF first, pass `--guidance-order uff_vina` to `steeralign_single.py` or run the example with a separate output directory.

```bash
GUIDANCE_ORDER=uff_vina OUT_DIR=aligned_output/uff_vina ./run_example.sh
```

Both orders use SE(3) rigid motion and torsions for VinaSF and Cartesian updates for UFF. Reversing the order preserves the scales and update counts above. The output SDF records the order and VinaSF mode in `Guidance_Order` and `Vina_Update_Mode`.

To use Cartesian VinaSF updates in either order, set `--vina-update-mode cartesian`. For direct Python calls, the standard sequential sampler now defaults to `se3_torsion` in both orders. Advanced schedules and Tanimoto guidance still require Cartesian VinaSF updates.

The default [steeralign_250.pt](checkpoints/steeralign_250.pt) contains the raw weights after 499,500 optimizer steps on the ECFP4 ≤ 0.4 training split. Its SHA-256 is `83c5e5fc1585bc93c6f5896ec8f039fb938c8bf8b068ecaa07c81a3ae9bd1bd1`. The loader uses the stored model settings and prediction target. It treats untagged legacy weights as delta models. Passing an alternative checkpoint keeps the current sampling settings.

## Training and fine-tuning

The epoch-250 training split contains 63,952 pairs. Both ligands in each pair have maximum ECFP4 Tanimoto similarity ≤ 0.4 to the evaluation ligands. The training pickle is distributed separately. Its expected filename is `data/train_data_ecfp4_le_0p4.pkl` and its SHA-256 is `06b7f6a9bce1e0841df84d357792cf7e721c613c62b0a17d77e28d5cc94cd54f`. The [earlier training data download](https://drive.google.com/file/d/1I2tNLJV9kDrTnXoDbQFFXNFshGZ2GvsO/view?usp=sharing) is for the original `train_data.pkl`. Check the hash before using any download to reproduce this split.

Each pair contains `atom_type`, `edge_index`, `edge_type`, `pos` and the corresponding template fields with an `_r` suffix. Use a trusted pickle. The host loader accepts PyG records or dictionaries. The optional CUDA cache expects paired PyG records.

To train from scratch with the GPU data cache used in the original run, use the following command.

```bash
python train.py \
  --data-path data/train_data_ecfp4_le_0p4.pkl \
  --data-on-gpu 1 --num-workers 0 --batch-size 32 \
  --iter-num 250 --save-dir checkpoints/train_runs/fresh
```

For a small fine-tuning check, initialize the model from the supplied weights.

```bash
python train.py \
  --data-path data/train_data_ecfp4_le_0p4.pkl \
  --checkpoint checkpoints/steeralign_250.pt \
  --iter-num 1 --max-items 64 --batch-size 8 \
  --save-dir checkpoints/train_runs/check
```

`--checkpoint` initializes the weights at epoch zero. Its target must match `--prediction-target`, which defaults to `x0`. For a legacy checkpoint specify `--prediction-target delta`. To continue a trusted training run, use `--resume <save-dir>/latest.pt` with the original data and training settings. `--iter-num` counts total epochs including completed ones.

The training directory contains raw and EMA weights (`final.pt` and `ema/final.pt`), full resume state (`latest.pt`), run configuration, status and metrics. Use a new save directory for each fresh run.

## Tests

```bash
python -m unittest discover -s tests -v
```

The CPU tests cover both checkpoint formats, both guidance orders and VinaSF update modes, pose selection, pocket-frame RMSD and the complete 20-pose example.

## License

The [MIT License](LICENSE) applies to both the SteerAlign source code and the trained model weights distributed with this repository, including [steeralign_250.pt](checkpoints/steeralign_250.pt).

## Citation

If you use SteerAlign, please cite:

```bibtex
@article{kim2026steeralign,
  title   = {SteerAlign: Pocket-Guided Diffusion for Flexible Molecular Alignment},
  author  = {Kim, Iljung and Cho, Yujin and Noh, Yung-Kyun and Joo, Keehyoung},
  journal = {Under review},
  year    = {2026},
  note    = {Manuscript under review}
}
```
