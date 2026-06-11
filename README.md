# SteerAlign Single-Example Inference

This repository contains a minimal SteerAlign inference example. It keeps the core model and sampler code, plus one small DISCO highlight case, but removes benchmark runners, logs, datasets, notebooks, and paper-analysis scripts.

Input:

- `query.sdf`: query ligand to generate/align
- `reference.sdf`: template/reference ligand in the target binding-mode frame
- `receptor.pdb`: receptor or pocket in the same coordinate frame as `reference.sdf`
- `checkpoints/steeralign_1370.pt`: trained SteerAlign checkpoint for the example

## Install

```bash
conda env create -f environment.yml
conda activate steeralign
```

The full guided sampler uses these PyTorch guidance packages, installed from GitHub by `environment.yml`:

- `uff_torch` from `https://github.com/kim-iljung/UFF_PyTorch.git`
- `vinasf_torch` from `https://github.com/kim-iljung/VinaSF_PyTorch.git`

If those modules are not installed, run with `--uff-guidance-scale 0 --vina-guidance-scale 0`.

## DISCO Highlight Example

The checked-in example is from the saved highlight montage case `HS90A/3B24`.

- Query ligand: `examples/disco_highlight/query_3B24_ChI.sdf`
- Template ligand: `examples/disco_highlight/template_4YKY_ChI.sdf`
- Template protein: `examples/disco_highlight/template_4YKY_PRO.pdb`
- Original reference result: Vina-selected Top-1 RMSD was about `1.33 A` for `bio5_default`, seed 1.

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

Or use the root wrapper script:

```bash
./run_example.sh
```

The `--ground-truth` argument is only used to annotate generated poses with `RMSD_to_GroundTruth`; SteerAlign does not use it during sampling.

## Custom Run

Full SteerAlign-style guided sampling:

```bash
python steeralign_single.py \
  --query path/to/query.sdf \
  --reference path/to/reference.sdf \
  --receptor path/to/receptor.pdb \
  --ground-truth path/to/query_crystal_pose.sdf \
  --checkpoint checkpoints/steeralign_1370.pt \
  --num-samples 20 \
  --out-dir aligned_output
```

Unguided fallback when optional guidance modules are unavailable:

```bash
python steeralign_single.py \
  --query path/to/query.sdf \
  --reference path/to/reference.sdf \
  --receptor path/to/receptor.pdb \
  --checkpoint checkpoints/steeralign_1370.pt \
  --vina-guidance-scale 0 \
  --uff-guidance-scale 0
```

Outputs:

- `aligned_output/steeralign_poses.sdf`
- `aligned_output/reference.sdf`
- `aligned_output/receptor.pdb`
- `aligned_output/view_alignment.pml`

Open the result in PyMOL:

```bash
pymol aligned_output/view_alignment.pml
```

## Repository Layout

- `steeralign_single.py`: minimal one-query inference runner.
- `checkpoints/steeralign_1370.pt`: example checkpoint.
- `models/`: SteerAlign/DiffAlign model and sampler implementation.
- `utils/`: chemistry and geometry helpers used by the sampler.
- `pocket_crop.py`, `receptor_pdb.py`: receptor loading and pocket cropping utilities.
- `examples/`: placeholder for local input files.
