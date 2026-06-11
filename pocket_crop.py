from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

from rdkit import Chem


def _residue_key(atom: Chem.Atom) -> tuple:
    info = atom.GetPDBResidueInfo()
    if info is None:
        return ("atom", atom.GetIdx())
    return (
        str(info.GetChainId()).strip(),
        int(info.GetResidueNumber()),
        str(info.GetInsertionCode()).strip(),
        str(info.GetResidueName()).strip(),
    )


def _heavy_atom_positions(mol: Chem.Mol) -> list[tuple[float, float, float]]:
    if mol is None or mol.GetNumConformers() == 0:
        return []
    conf = mol.GetConformer(0)
    coords: list[tuple[float, float, float]] = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() <= 1:
            continue
        pos = conf.GetAtomPosition(atom.GetIdx())
        coords.append((float(pos.x), float(pos.y), float(pos.z)))
    return coords


def _within_cutoff(
    point: tuple[float, float, float],
    ligand_points: Iterable[tuple[float, float, float]],
    cutoff_sq: float,
) -> bool:
    x, y, z = point
    for lx, ly, lz in ligand_points:
        dx = x - lx
        dy = y - ly
        dz = z - lz
        if dx * dx + dy * dy + dz * dz <= cutoff_sq:
            return True
    return False


def submol_from_atom_indices(mol: Chem.Mol, atom_indices: list[int]) -> Chem.Mol | None:
    if mol is None or mol.GetNumConformers() == 0 or not atom_indices:
        return None

    selected = set(atom_indices)
    old_to_new: dict[int, int] = {}
    rw = Chem.RWMol()
    for old_idx in atom_indices:
        atom = Chem.Atom(mol.GetAtomWithIdx(old_idx))
        old_to_new[old_idx] = rw.AddAtom(atom)

    for bond in mol.GetBonds():
        begin = bond.GetBeginAtomIdx()
        end = bond.GetEndAtomIdx()
        if begin not in selected or end not in selected:
            continue
        rw.AddBond(old_to_new[begin], old_to_new[end], bond.GetBondType())
        new_bond = rw.GetBondBetweenAtoms(old_to_new[begin], old_to_new[end])
        if new_bond is not None:
            new_bond.SetIsAromatic(bond.GetIsAromatic())

    out = rw.GetMol()
    conf_in = mol.GetConformer(0)
    conf_out = Chem.Conformer(len(atom_indices))
    conf_out.Set3D(True)
    for old_idx, new_idx in old_to_new.items():
        conf_out.SetAtomPosition(new_idx, conf_in.GetAtomPosition(old_idx))
    out.AddConformer(conf_out, assignId=True)
    out.UpdatePropertyCache(strict=False)
    return out


def crop_receptor_to_ligand_residues(
    receptor_mol: Chem.Mol,
    ligand_mol: Chem.Mol,
    cutoff: float = 6.0,
) -> Chem.Mol:
    """Keep whole receptor residues with any heavy atom within cutoff of ligand heavy atoms."""
    if receptor_mol is None or ligand_mol is None or cutoff <= 0.0:
        return receptor_mol
    if receptor_mol.GetNumConformers() == 0 or ligand_mol.GetNumConformers() == 0:
        return receptor_mol

    ligand_points = _heavy_atom_positions(ligand_mol)
    if not ligand_points:
        return receptor_mol

    rec_conf = receptor_mol.GetConformer(0)
    cutoff_sq = float(cutoff) * float(cutoff)
    selected_residues = set()
    for atom in receptor_mol.GetAtoms():
        if atom.GetAtomicNum() <= 1:
            continue
        pos = rec_conf.GetAtomPosition(atom.GetIdx())
        point = (float(pos.x), float(pos.y), float(pos.z))
        if _within_cutoff(point, ligand_points, cutoff_sq):
            selected_residues.add(_residue_key(atom))

    if not selected_residues:
        return receptor_mol

    atom_indices = [
        atom.GetIdx()
        for atom in receptor_mol.GetAtoms()
        if _residue_key(atom) in selected_residues
    ]
    cropped = submol_from_atom_indices(receptor_mol, atom_indices)
    if cropped is None or cropped.GetNumAtoms() == 0:
        return receptor_mol
    cropped.SetIntProp("PocketCropOriginalAtoms", int(receptor_mol.GetNumAtoms()))
    cropped.SetIntProp("PocketCropAtoms", int(cropped.GetNumAtoms()))
    cropped.SetIntProp("PocketCropResidues", int(len(selected_residues)))
    cropped.SetDoubleProp("PocketCropCutoffA", float(cutoff))
    return cropped


def write_cropped_receptor_pdb(
    receptor_mol: Chem.Mol,
    out_path: Path,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Chem.MolToPDBFile(receptor_mol, str(out_path))
    return out_path

