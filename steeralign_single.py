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
import shutil
from pathlib import Path
from typing import Optional

import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolAlign
from rdkit.Geometry import Point3D
from torch_geometric.data import Batch, Data

from models.epsnet.diffusion import DiffAlign
from pocket_crop import crop_receptor_to_ligand_residues
from receptor_pdb import load_pdb_mol_safely
from utils.chem import set_rdmol_positions


RDLogger.DisableLog("rdApp.*")


DROP_SUFFIXES = {
    "betas",
    "alphas",
    "alphas_cumprod",
    "alphas_cumprod_prev",
    "sqrt_alphas",
    "sqrt_alphas_cumprod",
    "sqrt_one_minus_alphas_cumprod",
    "posterior_variance",
    "posterior_mean_coef1",
    "posterior_mean_coef2",
    "snr_weights",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Single-example SteerAlign inference.")
    parser.add_argument("--query", required=True, type=Path, help="Query ligand SDF.")
    parser.add_argument("--reference", required=True, type=Path, help="Reference ligand SDF.")
    parser.add_argument("--receptor", required=True, type=Path, help="Receptor or pocket PDB.")
    parser.add_argument("--checkpoint", required=True, type=Path, help="Trained SteerAlign checkpoint.")
    parser.add_argument(
        "--ground-truth",
        type=Path,
        default=None,
        help="Optional SDF used only for RMSD reporting. For DISCO examples, this is the query crystal pose.",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("aligned_output"))
    parser.add_argument("--num-samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="cuda", help="'cuda', 'cpu', or a torch device string.")

    parser.add_argument("--vina-guidance-scale", type=float, default=0.05)
    parser.add_argument("--vina-inner-steps", type=int, default=4)
    parser.add_argument("--uff-guidance-scale", type=float, default=0.05)
    parser.add_argument("--uff-inner-steps", type=int, default=8)
    parser.add_argument("--guidance-order", choices=["vina_tani_uff", "uff_vina"], default="vina_tani_uff")

    parser.add_argument("--use-self-condition", type=int, choices=[0, 1], default=1)
    parser.add_argument("--self-condition-use-steered-x0", type=int, choices=[0, 1], default=1)
    parser.add_argument("--self-condition-scale", type=float, default=1.0)

    parser.add_argument("--use-harmonic-prior", type=int, choices=[0, 1], default=1)
    parser.add_argument("--harmonic-spring-k", type=float, default=10.0)
    parser.add_argument("--harmonic-langevin-steps", type=int, default=50)

    parser.add_argument("--noise-temperature", type=float, default=1.0)
    parser.add_argument("--cfg-scale", type=float, default=1.0)
    parser.add_argument("--transition-mode", choices=["ddpm", "vpsde"], default="ddpm")
    parser.add_argument("--pocket-residue-cutoff", type=float, default=6.0)
    parser.add_argument("--sanitize-output", type=int, choices=[0, 1], default=1)
    return parser.parse_args()


def require_file(path: Path) -> None:
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(path)


def load_first_sdf(path: Path, *, sanitize: bool = False, remove_hs: bool = True) -> Chem.Mol:
    require_file(path)
    supplier = Chem.SDMolSupplier(str(path), sanitize=sanitize, removeHs=remove_hs)
    for mol in supplier:
        if mol is not None and mol.GetNumConformers() > 0:
            return prepare_ligand_mol(mol)
    raise ValueError(f"No valid 3D molecule found in {path}")


def remove_all_hydrogens(mol: Chem.Mol) -> Chem.Mol:
    rw_mol = Chem.RWMol(Chem.Mol(mol))
    hydrogen_indices = [atom.GetIdx() for atom in rw_mol.GetAtoms() if atom.GetAtomicNum() == 1]
    for idx in reversed(hydrogen_indices):
        rw_mol.RemoveAtom(idx)
    out = rw_mol.GetMol()
    out.UpdatePropertyCache(strict=False)
    Chem.SanitizeMol(out, catchErrors=True)
    return out


def prepare_ligand_mol(mol: Chem.Mol) -> Chem.Mol:
    mol = remove_all_hydrogens(mol)
    if mol.GetNumAtoms() == 0 or mol.GetNumConformers() == 0:
        raise ValueError("Ligand is empty or has no conformer after hydrogen removal")
    return mol


def prepare_receptor_mol(receptor_path: Path) -> Chem.Mol:
    require_file(receptor_path)
    receptor = load_pdb_mol_safely(receptor_path, sanitize=False, removeHs=True)
    if receptor is None or receptor.GetNumAtoms() == 0 or receptor.GetNumConformers() == 0:
        raise ValueError(f"Could not load receptor PDB: {receptor_path}")
    return remove_all_hydrogens(receptor)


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


def shift_mol_positions(mol: Chem.Mol, shift: torch.Tensor) -> Chem.Mol:
    out = Chem.Mol(mol)
    conf = out.GetConformer(0)
    sx, sy, sz = [float(x) for x in shift.tolist()]
    for idx in range(out.GetNumAtoms()):
        pos = conf.GetAtomPosition(idx)
        conf.SetAtomPosition(idx, Point3D(pos.x - sx, pos.y - sy, pos.z - sz))
    return out


def extract_state_dict(obj):
    if isinstance(obj, dict):
        for key in ("state_dict", "model", "module", "net"):
            if key in obj and isinstance(obj[key], dict):
                return obj[key]
    return obj


def load_checkpoint(model: DiffAlign, checkpoint: Path) -> None:
    require_file(checkpoint)
    state_dict = extract_state_dict(torch.load(str(checkpoint), map_location="cpu"))
    if not isinstance(state_dict, dict):
        raise ValueError(f"Unsupported checkpoint format: {checkpoint}")

    cleaned = {}
    model_state = model.state_dict()
    for key, value in state_dict.items():
        key = key.removeprefix("module.")
        if key.split(".")[-1] in DROP_SUFFIXES:
            continue
        if key in model_state and hasattr(value, "shape") and tuple(value.shape) != tuple(model_state[key].shape):
            continue
        cleaned[key] = value

    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    if missing:
        print(f"[WARN] missing checkpoint keys: {len(missing)}")
    if unexpected:
        print(f"[WARN] unexpected checkpoint keys: {len(unexpected)}")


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

hide everything
show cartoon, receptor
show sticks, reference_ligand
show sticks, steeralign_poses
color gray80, receptor
color cyan, reference_ligand
color orange, steeralign_poses
set stick_radius, 0.18
set cartoon_transparency, 0.35
zoom reference_ligand or steeralign_poses, 8
"""
    (out_dir / "view_alignment.pml").write_text(script, encoding="utf-8")


def best_rmsd(mol: Chem.Mol, ref: Chem.Mol) -> Optional[float]:
    try:
        return float(rdMolAlign.GetBestRMS(Chem.RemoveHs(mol), Chem.RemoveHs(ref)))
    except Exception:
        return None


def main() -> None:
    args = parse_args()
    if args.num_samples <= 0:
        raise ValueError("--num-samples must be positive")

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = choose_device(args.device)
    query_mol = load_first_sdf(args.query, sanitize=False, remove_hs=True)
    reference_mol = load_first_sdf(args.reference, sanitize=False, remove_hs=True)
    gt_mol = None
    if args.ground_truth is not None:
        gt_mol = load_first_sdf(args.ground_truth, sanitize=False, remove_hs=True)
    receptor_mol = prepare_receptor_mol(args.receptor)

    receptor_mol = crop_receptor_to_ligand_residues(
        receptor_mol,
        reference_mol,
        cutoff=float(args.pocket_residue_cutoff),
    )

    reference_data = mol_to_graph_data_obj(reference_mol)
    query_data = mol_to_graph_data_obj(query_mol)
    mean_pos = reference_data.pos.mean(dim=0)

    reference_data.pos = reference_data.pos - mean_pos
    query_data.pos = query_data.pos - mean_pos
    centered_receptor = shift_mol_positions(receptor_mol, mean_pos)

    query_batch = Batch.from_data_list([query_data.clone() for _ in range(args.num_samples)]).to(device)
    reference_batch = Batch.from_data_list([reference_data.clone() for _ in range(args.num_samples)]).to(device)

    model = DiffAlign()
    load_checkpoint(model, args.checkpoint)
    model = model.to(device).eval()

    query_mols = [Chem.Mol(query_mol) for _ in range(args.num_samples)]
    pocket_mols = [Chem.Mol(centered_receptor) for _ in range(args.num_samples)]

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
            guidance_order=str(args.guidance_order),
            transition_mode=str(args.transition_mode),
        )

    if pos_gen is None or pos_gen.numel() == 0 or not torch.isfinite(pos_gen).all():
        raise RuntimeError("SteerAlign sampling failed: empty or non-finite coordinates")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_sdf = args.out_dir / "steeralign_poses.sdf"
    generated = (pos_gen.detach().cpu() + mean_pos).view(args.num_samples, query_data.num_nodes, 3)

    with Chem.SDWriter(str(out_sdf)) as writer:
        rmsd_values = []
        for pose_idx in range(args.num_samples):
            mol = set_rdmol_positions(query_mol, generated[pose_idx])
            mol.SetProp("Pose_ID", str(pose_idx + 1))
            mol.SetProp("Method", "SteerAlign")
            mol.SetProp("Checkpoint", str(args.checkpoint))
            mol.SetProp("Vina_Guidance_Scale", f"{float(args.vina_guidance_scale):.6f}")
            mol.SetProp("UFF_Guidance_Scale", f"{float(args.uff_guidance_scale):.6f}")
            mol.SetProp("Use_Self_Condition", str(int(bool(args.use_self_condition))))
            mol.SetProp("Use_Harmonic_Prior", str(int(bool(args.use_harmonic_prior))))
            try:
                ff = AllChem.UFFGetMoleculeForceField(mol)
                if ff is not None:
                    mol.SetProp("UFF_Energy", f"{float(ff.CalcEnergy()):.6f}")
            except Exception:
                pass
            if gt_mol is not None:
                rmsd = best_rmsd(mol, gt_mol)
                if rmsd is not None:
                    rmsd_values.append(rmsd)
                    mol.SetProp("RMSD_to_GroundTruth", f"{rmsd:.6f}")
            if bool(args.sanitize_output):
                Chem.SanitizeMol(mol, catchErrors=True)
            writer.write(mol)

    shutil.copy2(args.reference, args.out_dir / "reference.sdf")
    shutil.copy2(args.receptor, args.out_dir / "receptor.pdb")
    write_pymol_script(args.out_dir)

    print(f"wrote {out_sdf}")
    print(f"wrote {args.out_dir / 'view_alignment.pml'}")
    if rmsd_values:
        print(f"best RMSD to ground truth: {min(rmsd_values):.4f} A")


if __name__ == "__main__":
    main()
