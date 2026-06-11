from __future__ import annotations

from pathlib import Path
from typing import Optional

from rdkit import Chem


_ONE_LETTER_ELEMENTS = {
    "B",
    "C",
    "F",
    "H",
    "I",
    "K",
    "N",
    "O",
    "P",
    "S",
    "U",
    "V",
    "W",
    "Y",
}
_TWO_LETTER_ELEMENTS = {
    "AC",
    "AG",
    "AL",
    "AM",
    "AR",
    "AS",
    "AT",
    "AU",
    "BA",
    "BE",
    "BH",
    "BI",
    "BK",
    "BR",
    "CA",
    "CD",
    "CE",
    "CF",
    "CL",
    "CM",
    "CN",
    "CO",
    "CR",
    "CS",
    "CU",
    "DB",
    "DS",
    "DY",
    "ER",
    "ES",
    "EU",
    "FE",
    "FL",
    "FM",
    "FR",
    "GA",
    "GD",
    "GE",
    "HE",
    "HF",
    "HG",
    "HO",
    "HS",
    "IN",
    "IR",
    "KR",
    "LA",
    "LI",
    "LR",
    "LU",
    "LV",
    "MC",
    "MD",
    "MG",
    "MN",
    "MO",
    "MT",
    "NA",
    "NB",
    "ND",
    "NE",
    "NH",
    "NI",
    "NO",
    "NP",
    "OS",
    "PA",
    "PB",
    "PD",
    "PM",
    "PO",
    "PR",
    "PT",
    "PU",
    "RA",
    "RB",
    "RE",
    "RF",
    "RG",
    "RH",
    "RN",
    "RU",
    "SB",
    "SC",
    "SE",
    "SG",
    "SI",
    "SM",
    "SN",
    "SR",
    "TA",
    "TB",
    "TC",
    "TE",
    "TH",
    "TI",
    "TL",
    "TM",
    "TS",
    "XE",
    "YB",
    "ZN",
    "ZR",
}


def _canonical_element(symbol: str) -> str:
    symbol = "".join(ch for ch in symbol.strip() if ch.isalpha()).upper()
    if not symbol:
        return ""
    if len(symbol) >= 2 and symbol[:2] in _TWO_LETTER_ELEMENTS:
        return symbol[:2]
    if symbol[0] in _ONE_LETTER_ELEMENTS:
        return symbol[0]
    return ""


def _line_element(line: str) -> str:
    if len(line) >= 78:
        return _canonical_element(line[76:78])
    return ""


def _infer_element_from_atom_name(line: str) -> str:
    atom_name = line[12:16] if len(line) >= 16 else ""
    stripped = "".join(ch for ch in atom_name.strip() if ch.isalpha()).upper()
    residue_name = line[17:20].strip().upper() if len(line) >= 20 else ""
    if atom_name.startswith(" "):
        if len(stripped) >= 2 and stripped[:2] in _TWO_LETTER_ELEMENTS and residue_name.startswith(stripped[:2]):
            return stripped[:2]
        return _canonical_element(stripped[:1])
    return _canonical_element(atom_name)


def normalize_pdb_element_columns(pdb_text: str) -> str:
    lines = []
    changed = False
    for line in pdb_text.splitlines(keepends=True):
        if not (line.startswith("ATOM") or line.startswith("HETATM")):
            lines.append(line)
            continue

        current = _line_element(line)
        if current:
            lines.append(line)
            continue

        inferred = _infer_element_from_atom_name(line)
        if not inferred:
            lines.append(line)
            continue

        newline = "\n" if line.endswith("\n") else ""
        body = line[:-1] if newline else line
        if len(body) < 78:
            body = body.ljust(78)
        lines.append(body[:76] + f"{inferred:>2}" + body[78:] + newline)
        changed = True

    return "".join(lines) if changed else pdb_text


def load_pdb_mol_safely(path: str | Path, *, sanitize: bool = False, removeHs: bool = True) -> Optional[Chem.Mol]:
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None

    normalized = normalize_pdb_element_columns(text)
    if normalized != text:
        mol = Chem.MolFromPDBBlock(normalized, sanitize=sanitize, removeHs=removeHs)
        if mol is not None:
            return mol

    return Chem.MolFromPDBFile(str(path), sanitize=sanitize, removeHs=removeHs)
