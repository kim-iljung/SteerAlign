# SteerAlign

Minimal SteerAlign inference repository with the core model/sampler, one trained checkpoint, and one DISCO highlight example.

This repository is intentionally small: it includes the files needed to run a single ligand-alignment example, while excluding full benchmark datasets, large generated outputs, notebooks, and analysis logs.

## Included

- `steeralign_single.py`: single-example SteerAlign inference runner.
- `train.py`: single-GPU training/fine-tuning script.
- `models/`: SteerAlign/DiffAlign model and sampler implementation.
- `utils/`: chemistry and Gaussian-overlap helper code used by the sampler.
- `pocket_crop.py`, `receptor_pdb.py`: receptor loading and pocket-cropping utilities.
- `checkpoints/steeralign_1370.pt`: trained checkpoint used by the example.
- `examples/disco_highlight/`: DISCO example inputs from the `HS90A/3B24` highlight case.

## Method Overview

SteerAlign is a pocket-guided diffusion method for flexible molecular alignment. Given a query ligand, a template ligand, and a protein pocket in the template frame, it generates query conformations and poses that preserve the reference binding mode while reducing pocket clashes.

The learned denoiser is a ligand-only conditional prior: it models query coordinates conditioned on the template ligand graph and coordinates, without using receptor atoms during training. The network is E(3)-equivariant and predicts coordinate residuals with an intra-graph EGNN, a query-template cross-graph attention aligner, and a second EGNN refinement stage. Optional self-conditioning feeds previous denoising predictions back through invariant node, edge, and coordinate-gate features.

Pocket information is introduced at inference time by plug-and-play steering. Reverse diffusion starts from a topology-aware harmonic prior, then applies differentiable energy gradients from UFF and VinaSF to the reconstructed clean-coordinate estimate. Multiple candidate poses are generated and re-ranked with VinaSF to select the Top-1 pose.

This repository is intended for template-guided hit expansion, lead optimization, and scaffold hopping cases where a high-quality co-crystal template ligand is available. It is not designed as a blind docking workflow without a reference pose.

## Installation

```bash
conda env create -f environment.yml
conda activate steeralign
```

`environment.yml` installs the guidance packages directly from GitHub:

- `UFF_PyTorch`: `https://github.com/kim-iljung/UFF_PyTorch.git`
- `VinaSF_PyTorch`: `https://github.com/kim-iljung/VinaSF_PyTorch.git`

If those optional guidance packages are unavailable, inference can still be run without UFF/VinaSF guidance by setting:

```bash
--uff-guidance-scale 0 --vina-guidance-scale 0
```

## Training Data

The training data is distributed separately as `train_data.pkl`:

```text
https://drive.google.com/file/d/1I2tNLJV9kDrTnXoDbQFFXNFshGZ2GvsO/view?usp=sharing
```

Place the downloaded file at:

```text
data/train_data.pkl
```

The training data is not committed to Git because it is a dataset artifact. The included checkpoint is enough to run the example below.

## Training / Fine-tuning

After downloading `train_data.pkl` to `data/train_data.pkl`, run:

```bash
python train.py \
  --data-path data/train_data.pkl \
  --checkpoint checkpoints/steeralign_1370.pt \
  --save-dir checkpoints/train_runs \
  --iter-num 100
```

The training script reads paired query/template ligand graphs from the pickle file and expects each record to contain:

```text
atom_type, edge_index, edge_type, pos
atom_type_r, edge_index_r, edge_type_r, pos_r
```

It saves regular and EMA checkpoints under `checkpoints/train_runs/`. Those generated checkpoints are ignored by Git; only `checkpoints/steeralign_1370.pt` is committed.

For a quick loader smoke test on a small subset:

```bash
python train.py \
  --data-path data/train_data.pkl \
  --checkpoint checkpoints/steeralign_1370.pt \
  --save-dir checkpoints/train_runs \
  --iter-num 1 \
  --max-items 64 \
  --batch-size 8
```

## Quick Start

Run the checked-in DISCO highlight example:

```bash
./run_example.sh
```

The script uses:

- Query ligand: `examples/disco_highlight/query_3B24_ChI.sdf`
- Template ligand: `examples/disco_highlight/template_4YKY_ChI.sdf`
- Template protein: `examples/disco_highlight/template_4YKY_PRO.pdb`
- Checkpoint: `checkpoints/steeralign_1370.pt`

The original reference run for this case had Vina-selected Top-1 RMSD of about `1.33 A` for `bio5_default`, seed 1.

Outputs are written to:

```text
aligned_output/hs90a_3b24/
```

Open the result in PyMOL:

```bash
pymol aligned_output/hs90a_3b24/view_alignment.pml
```

## Custom Inference

```bash
python steeralign_single.py \
  --query path/to/query.sdf \
  --reference path/to/template_ligand.sdf \
  --receptor path/to/template_protein.pdb \
  --checkpoint checkpoints/steeralign_1370.pt \
  --num-samples 20 \
  --out-dir aligned_output/custom_case
```

If you have the query crystal pose and want RMSD annotations in the generated SDF:

```bash
python steeralign_single.py \
  --query path/to/query.sdf \
  --reference path/to/template_ligand.sdf \
  --receptor path/to/template_protein.pdb \
  --ground-truth path/to/query_crystal_pose.sdf \
  --checkpoint checkpoints/steeralign_1370.pt \
  --num-samples 20 \
  --out-dir aligned_output/custom_case
```

The `--ground-truth` file is used only for reporting `RMSD_to_GroundTruth`; it is not used by the sampler.

## Main Outputs

- `steeralign_poses.sdf`: generated query poses.
- `reference.sdf`: copied template ligand.
- `receptor.pdb`: copied template protein.
- `view_alignment.pml`: PyMOL visualization script.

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

## Notes

- Generated outputs are ignored by Git under `aligned_output/`.
- Local datasets should go under `data/`.
- Arbitrary `.sdf`, `.pdb`, and `.pt` files are ignored by default, except for the checked-in DISCO example and `checkpoints/steeralign_1370.pt`.
