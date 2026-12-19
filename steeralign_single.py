#!/usr/bin/env python3
"""Run SteerAlign on one query/reference/receptor example.

Inputs:
  - query ligand SDF: ligand to generate/align
  - reference ligand SDF: ligand already in the desired binding-mode frame
  - receptor PDB: receptor or pocket in the same frame as the reference ligand

The script writes a multi-pose SDF containing SteerAlign-generated query poses.
"""

from __future__ import annotations

import argparse
import io
import math
import shutil
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from torch_geometric.data import Batch, Data

from pocket_crop import crop_receptor_to_ligand_residues
from receptor_pdb import load_pdb_mol_safely
from utils.checkpoint_metadata import load_diffalign_checkpoint
from utils.chem import receptor_frame_rmsd, set_rdmol_positions
from utils.runtime import configure_runtime
from vinasf_torch import VinaSFTorch


RDLogger.DisableLog("rdApp.*")


DEFAULT_CHECKPOINT = Path(__file__).resolve().parent / "checkpoints" / "steeralign_250.pt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Single-example SteerAlign inference.")
    parser.add_argument("--query", required=True, type=Path, help="Query ligand SDF.")
    parser.add_argument("--reference", required=True, type=Path, help="Reference ligand SDF.")
    parser.add_argument("--receptor", required=True, type=Path, help="Receptor or pocket PDB.")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT, type=Path, help="Trained SteerAlign checkpoint.")
    parser.add_argument(
        "--ground-truth",
        type=Path,
        default=None,
        help="Query crystal pose in the same receptor frame. Only used to report heavy-atom RMSD without fitting.",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("aligned_output"))
    parser.add_argument("--num-samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="cuda", help="'cuda', 'cpu', or a torch device string.")

    parser.add_argument("--vina-guidance-scale", type=float, default=0.1)
    parser.add_argument("--vina-inner-steps", type=int, default=8)
    parser.add_argument(
        "--vina-update-mode", choices=["se3_torsion", "cartesian"], default="se3_torsion",
        help="VinaSF update in either order (default: rigid motion and torsions).",
    )
    parser.add_argument("--uff-guidance-scale", type=float, default=0.01)
    parser.add_argument("--uff-inner-steps", type=int, default=16)
    parser.add_argument(
        "--guidance-order", choices=["vina_tani_uff", "uff_vina"], default="vina_tani_uff",
        help="Apply VinaSF before UFF (default) or after UFF (uff_vina) at each reverse step.",
    )

    parser.add_argument("--use-self-condition", type=int, choices=[0, 1], default=0)
    parser.add_argument("--self-condition-use-steered-x0", type=int, choices=[0, 1], default=1)
    parser.add_argument("--self-condition-scale", type=float, default=1.0)

    parser.add_argument("--use-harmonic-prior", type=int, choices=[0, 1], default=0)
    parser.add_argument("--harmonic-spring-k", type=float, default=10.0)
    parser.add_argument("--harmonic-langevin-steps", type=int, default=50)

    parser.add_argument("--noise-temperature", type=float, default=0.5)
    parser.add_argument("--cfg-scale", type=float, default=1.0)
    parser.add_argument("--transition-mode", choices=["ddpm", "vpsde"], default="ddpm")
    parser.add_argument("--pocket-residue-cutoff", type=float, default=6.0)
    parser.add_argument("--sanitize-output", type=int, choices=[0, 1], default=1)
    return parser.parse_args()


def require_file(path: Path) -> None:
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(path)


def load_first_sdf(path: Path) -> Chem.Mol:
    require_file(path)
    supplier = Chem.SDMolSupplier(str(path), sanitize=True, removeHs=True)
    for mol in supplier:
        if mol is not None and mol.GetNumAtoms() and mol.GetNumConformers():
            return mol
    raise ValueError(f"No valid 3D molecule found in {path}")


def query_topology(path: Path) -> Chem.Mol:
    """Use the same SMILES-only input and zero conformer as the evaluation worker."""
    query = Chem.MolFromSmiles(Chem.MolToSmiles(load_first_sdf(path)))
    if query is None or any(atom.GetAtomicNum() <= 1 for atom in query.GetAtoms()):
        raise ValueError(f"Expected a heavy-atom query ligand in {path}")
    query.AddConformer(Chem.Conformer(query.GetNumAtoms()))
    return query


def prepare_receptor_mol(receptor_path: Path) -> Chem.Mol:
    require_file(receptor_path)
    receptor = load_pdb_mol_safely(receptor_path, sanitize=False, removeHs=True)
    if receptor is None or receptor.GetNumAtoms() == 0 or receptor.GetNumConformers() == 0:
        raise ValueError(f"Could not load receptor PDB: {receptor_path}")
    return receptor


def bond_type_to_int(bond: Chem.Bond) -> int:
    bond_type = bond.GetBondType()
    if bond_type == Chem.rdchem.BondType.SINGLE:
        return 1
    if bond_type == Chem.rdchem.BondType.DOUBLE:
        return 2
    if bond_type == Chem.rdchem.BondType.TRIPLE:
        return 3
    if bond_type == Chem.rdchem.BondType.AROMATIC:
        return 12
    return 1


def mol_to_graph_data_obj(mol: Chem.Mol) -> Data:
    atom_type = torch.tensor([atom.GetAtomicNum() for atom in mol.GetAtoms()], dtype=torch.long)

    edges: list[tuple[int, int]] = []
    edge_types: list[int] = []
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        bt = bond_type_to_int(bond)
        edges.extend([(i, j), (j, i)])
        edge_types.extend([bt, bt])

    if edges:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        edge_type = torch.tensor(edge_types, dtype=torch.long)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_type = torch.empty((0,), dtype=torch.long)

    pos = torch.tensor(mol.GetConformer(0).GetPositions(), dtype=torch.float32)
    data = Data(atom_type=atom_type, edge_index=edge_index, edge_type=edge_type, pos=pos)
    data.num_nodes = mol.GetNumAtoms()
    return data


def shift_mol_positions(mol: Chem.Mol, center: np.ndarray) -> Chem.Mol:
    out = Chem.Mol(mol)
    conf = out.GetConformer()
    for idx, pos in enumerate(conf.GetPositions()):
        conf.SetAtomPosition(idx, pos - center)
    return out


def sdf_roundtrip(poses: list[Chem.Mol]) -> list[Chem.Mol]:
    """Evaluate the coordinates at the precision used in the output SDF."""
    sdf = io.StringIO()
    with Chem.SDWriter(sdf) as writer:
        writer.SetKekulize(True)
        for pose in poses:
            writer.write(pose)
    encoded = io.BytesIO(sdf.getvalue().encode())
    reloaded = list(Chem.ForwardSDMolSupplier(encoded, sanitize=False, removeHs=True))
    if len(reloaded) != len(poses) or any(mol is None for mol in reloaded):
        raise ValueError("Failed to read back all generated poses")
    return reloaded


def rank_poses(poses: list[Chem.Mol], pocket: Chem.Mol, device: torch.device) -> int:
    """Rank by ascending VinaSF energy, breaking ties by generation order."""
    if len(poses) == 1:
        return 0
    scorer = VinaSFTorch.from_rdkit(pocket, poses[0]).to(device)
    positions = np.stack([mol.GetConformer().GetPositions() for mol in poses])
    coords = torch.as_tensor(positions, dtype=scorer.ligand.pose_heavy_atoms_coords.dtype, device=device)
    with torch.no_grad():
        scores = scorer.score(coords).reshape(-1).cpu().tolist()
    if len(scores) != len(poses) or not all(map(math.isfinite, scores)):
        raise ValueError("Invalid VinaSF scores")
    ranking = sorted(range(len(poses)), key=lambda i: (scores[i], i))
    for rank, idx in enumerate(ranking, 1):
        poses[idx].SetProp("VinaSF_Energy", str(scores[idx]))
        poses[idx].SetIntProp("VinaSF_Rank", rank)
    return ranking[0]


def choose_device(device_arg: str) -> torch.device:
    if device_arg.startswith("cuda") and not torch.cuda.is_available():
        print("[WARN] CUDA requested but unavailable; using CPU.")
        return torch.device("cpu")
    return torch.device(device_arg)


def write_pymol_script(out_dir: Path) -> None:
    script = """\
load receptor.pdb, receptor
load reference.sdf, reference_ligand
load steeralign_poses.sdf, steeralign_poses
load selected.sdf, selected_pose

hide everything
show cartoon, receptor
show sticks, reference_ligand
show sticks, steeralign_poses
show sticks, selected_pose
disable steeralign_poses
color gray80, receptor
color cyan, reference_ligand
color orange, steeralign_poses
color orange, selected_pose
set stick_radius, 0.18
set cartoon_transparency, 0.35
zoom reference_ligand or selected_pose, 8
"""
    (out_dir / "view_alignment.pml").write_text(script, encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.num_samples <= 0:
        raise ValueError("--num-samples must be positive")

    configure_runtime(seed=args.seed, deterministic=False, num_threads=2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = choose_device(args.device)
    model, info = load_diffalign_checkpoint(args.checkpoint, device=device)
    model.eval()
    print(f"Loaded {args.checkpoint} (target={info['prediction_target']}, steps={model.num_timesteps}, device={device})")

    query_mol = query_topology(args.query)
    reference_mol = load_first_sdf(args.reference)
    receptor_mol = prepare_receptor_mol(args.receptor)

    receptor_mol = crop_receptor_to_ligand_residues(
        receptor_mol,
        reference_mol,
        cutoff=float(args.pocket_residue_cutoff),
    )

    reference_data = mol_to_graph_data_obj(reference_mol)
    query_data = mol_to_graph_data_obj(query_mol)
    mean_pos = reference_mol.GetConformer().GetPositions().mean(axis=0)
    if not np.isfinite(mean_pos).all():
        raise ValueError("Non-finite reference coordinates")
    reference_data.pos -= torch.as_tensor(mean_pos, dtype=torch.float32)
    centered_receptor = shift_mol_positions(receptor_mol, mean_pos)

    query_batch = Batch.from_data_list([query_data.clone() for _ in range(args.num_samples)]).to(device)
    reference_batch = Batch.from_data_list([reference_data.clone() for _ in range(args.num_samples)]).to(device)

    query_mols = [Chem.Mol(query_mol) for _ in range(args.num_samples)]
    pocket_mols = [Chem.Mol(centered_receptor) for _ in range(args.num_samples)]

    # Model construction consumes random numbers. Start the sampling stream here.
    torch.manual_seed(args.seed)
    with torch.no_grad():
        pos_gen, _ = model.DDPM_Sampling_Heun_UFF_vina_wo_scheduling(
            query_batch=query_batch,
            reference_batch=reference_batch,
            query_mols=query_mols,
            pocket_mols=pocket_mols,
            cfg_scale=float(args.cfg_scale),
            use_self_condition=bool(args.use_self_condition),
            self_condition_use_steered_x0=bool(args.self_condition_use_steered_x0),
            self_condition_scale=float(args.self_condition_scale),
            noise_temperature=float(args.noise_temperature),
            use_harmonic_prior=bool(args.use_harmonic_prior),
            harmonic_spring_k=float(args.harmonic_spring_k),
            harmonic_langevin_steps=int(args.harmonic_langevin_steps),
            uff_guidance_scale=float(args.uff_guidance_scale),
            uff_inner_steps=int(args.uff_inner_steps),
            vina_guidance_scale=float(args.vina_guidance_scale),
            vina_inner_steps=int(args.vina_inner_steps),
            vina_update_mode=args.vina_update_mode,
            guidance_order=str(args.guidance_order),
            transition_mode=str(args.transition_mode),
        )

    if pos_gen is None or pos_gen.numel() == 0 or not torch.isfinite(pos_gen).all():
        raise RuntimeError("SteerAlign sampling failed: empty or non-finite coordinates")

    generated = pos_gen.detach().cpu().numpy().reshape(args.num_samples, query_data.num_nodes, 3) + mean_pos
    poses = []
    for pose_idx, positions in enumerate(generated, 1):
        mol = set_rdmol_positions(query_mol, positions)
        mol.SetIntProp("Pose_ID", pose_idx)
        mol.SetProp("Method", "SteerAlign")
        mol.SetProp("Checkpoint", str(args.checkpoint))
        mol.SetProp("Prediction_Target", info["prediction_target"])
        mol.SetIntProp("Generation_Seed", args.seed)
        mol.SetProp("Guidance_Order", args.guidance_order)
        mol.SetProp("Vina_Guidance_Scale", f"{args.vina_guidance_scale:.6f}")
        mol.SetIntProp("Vina_Inner_Steps", args.vina_inner_steps)
        mol.SetProp("Vina_Update_Mode", args.vina_update_mode)
        mol.SetProp("UFF_Guidance_Scale", f"{args.uff_guidance_scale:.6f}")
        mol.SetIntProp("UFF_Inner_Steps", args.uff_inner_steps)
        mol.SetIntProp("Use_Self_Condition", args.use_self_condition)
        mol.SetIntProp("Use_Harmonic_Prior", args.use_harmonic_prior)
        try:
            ff = AllChem.UFFGetMoleculeForceField(mol)
            if ff is not None:
                mol.SetProp("UFF_Energy", f"{ff.CalcEnergy():.6f}")
        except Exception as exc:
            mol.SetProp("UFF_Energy_Error", str(exc))
        if args.sanitize_output:
            Chem.SanitizeMol(mol)
        poses.append(mol)

    poses = sdf_roundtrip(poses)
    selected = rank_poses(poses, receptor_mol, device)
    print(f"Selected pose {selected + 1} of {len(poses)}")
    if args.ground_truth is not None:
        gt_mol = load_first_sdf(args.ground_truth)
        for mol in poses:
            try:
                rmsd = receptor_frame_rmsd(mol, gt_mol)
            except (ValueError, RuntimeError) as exc:
                print(f"[WARN] Cannot compare pose {mol.GetProp('Pose_ID')} to ground truth: {exc}")
                continue
            mol.SetProp("RMSD_to_GroundTruth", f"{rmsd:.6f}")
            mol.SetProp("RMSD_Method", "RDKit CalcRMS, heavy atoms, receptor frame, no fitting")
        if poses[selected].HasProp("RMSD_to_GroundTruth"):
            print(f"Selected pose RMSD (no fitting): {poses[selected].GetProp('RMSD_to_GroundTruth')} A")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_sdf = args.out_dir / "steeralign_poses.sdf"
    with Chem.SDWriter(str(out_sdf)) as writer:
        for mol in poses:
            writer.write(mol)
    with Chem.SDWriter(str(args.out_dir / "selected.sdf")) as writer:
        writer.write(poses[selected])

    shutil.copy2(args.reference, args.out_dir / "reference.sdf")
    shutil.copy2(args.receptor, args.out_dir / "receptor.pdb")
    write_pymol_script(args.out_dir)
    print(f"wrote {out_sdf}")
    print(f"wrote {args.out_dir / 'selected.sdf'}")
    print(f"wrote {args.out_dir / 'view_alignment.pml'}")


if __name__ == "__main__":
    main()
