"""Molecular geometries: read common formats, write .xyz or an ORCA coordinate block,
and build a 3D structure from a SMILES string (RDKit, optional). Standard library
only, except `smiles_to_geometry`, which imports RDKit when it is called.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from .inplint import Z

Atom = tuple[str, float, float, float]


class GeometryError(ValueError):
    """The input could not be read or built."""


@dataclass
class Geometry:
    atoms: list[Atom]
    charge: int | None = None          # None: the format does not say
    multiplicity: int | None = None
    source: str = ""
    notes: list[str] = field(default_factory=list)


def _element(label: str) -> str:
    m = re.match(r"[A-Za-z]{1,2}", label.strip())
    if not m:
        raise GeometryError(f"cannot read an element from {label!r}")
    a = m.group(0)
    if len(a) == 2 and a.capitalize() in Z:
        return a.capitalize()
    if a[0].capitalize() in Z:
        return a[0].capitalize()
    raise GeometryError(f"unknown element {label!r}")


def _floats(parts: list[str], what: str) -> tuple[float, float, float]:
    try:
        return float(parts[0]), float(parts[1]), float(parts[2])
    except (ValueError, IndexError):
        raise GeometryError(f"bad coordinates in {what}: {' '.join(parts)!r}") from None


def read_xyz(text: str) -> Geometry:
    lines = [l for l in text.splitlines()]
    if not lines or not lines[0].strip().isdigit():
        raise GeometryError("an .xyz file starts with the number of atoms")
    n = int(lines[0].strip())
    body = [l for l in lines[2:] if l.strip()][:n]
    if len(body) != n:
        raise GeometryError(f"the .xyz header says {n} atoms but {len(body)} are present")
    atoms = []
    for l in body:
        p = l.split()
        atoms.append((_element(p[0]), *_floats(p[1:4], "xyz")))
    geo = Geometry(atoms, source="xyz")
    comment = lines[1] if len(lines) > 1 else ""
    c = re.search(r"charge\s*=\s*(-?\d+)", comment)
    m = re.search(r"multiplicity\s*=\s*(\d+)", comment)
    if c and m:
        geo.charge, geo.multiplicity = int(c.group(1)), int(m.group(1))
    return geo


def read_mol(text: str) -> Geometry:
    """First molecule of a V2000 .mol / .sdf file."""
    lines = text.splitlines()
    if len(lines) < 4:
        raise GeometryError("not a molfile")
    if "V3000" in lines[3]:
        raise GeometryError("V3000 molfiles are not supported; use V2000 or .xyz")
    try:
        natoms = int(lines[3][0:3])
    except ValueError:
        raise GeometryError("bad counts line in the molfile") from None
    atoms = []
    for l in lines[4:4 + natoms]:
        p = l.split()
        atoms.append((_element(p[3]), *_floats(p[0:3], "molfile")))
    if len(atoms) != natoms:
        raise GeometryError("the molfile ends before all atoms were read")
    charge = 0
    for l in lines[4 + natoms:]:
        if l.startswith("M  CHG"):
            p = l.split()
            n = int(p[2])
            charge += sum(int(p[4 + 2 * i]) for i in range(n))
        if l.startswith("$$$$"):
            break
    return Geometry(atoms, charge=charge, source="mol")


def read_pdb(text: str) -> Geometry:
    atoms = []
    for l in text.splitlines():
        if l.startswith("ENDMDL"):
            break
        if l.startswith(("ATOM", "HETATM")):
            sym = l[76:78].strip() if len(l) >= 78 and l[76:78].strip() else l[12:16]
            atoms.append((_element(sym), *_floats([l[30:38], l[38:46], l[46:54]], "pdb")))
    if not atoms:
        raise GeometryError("no ATOM/HETATM records found")
    return Geometry(atoms, source="pdb", notes=["PDB files carry no charge or multiplicity"])


_XYZ_BLOCK = re.compile(
    r"^\*[ \t]*xyz[ \t]+(-?\d+)[ \t]+(\d+)[ \t]*\n(.*?)\n\*[ \t]*$", re.M | re.S | re.I)


def read_inp(text: str) -> Geometry:
    m = _XYZ_BLOCK.search(text)
    if not m:
        raise GeometryError("no inline '* xyz charge mult' block in the input")
    atoms = []
    for l in m.group(3).splitlines():
        if l.strip():
            p = l.split()
            atoms.append((_element(p[0]), *_floats(p[1:4], "input")))
    return Geometry(atoms, int(m.group(1)), int(m.group(2)), source="inp")


def read_out(text: str) -> Geometry:
    from .extract import parse_geometries
    geoms = parse_geometries(text)
    if not geoms:
        raise GeometryError("no geometry found in the output")
    return Geometry(list(geoms[-1]), source="out",
                    notes=["geometry of the last cycle printed in the output"])


_READERS = {".xyz": read_xyz, ".mol": read_mol, ".sdf": read_mol, ".pdb": read_pdb,
            ".inp": read_inp, ".out": read_out}


def read_geometry(path: Path) -> Geometry:
    path = Path(path)
    reader = _READERS.get(path.suffix.lower())
    if reader is None:
        raise GeometryError(f"unsupported format {path.suffix or '(no extension)'}; "
                            f"use one of {', '.join(sorted(_READERS))}")
    geo = reader(path.read_text(errors="replace"))
    geo.source = path.name
    return geo


def to_xyz(geo: Geometry, comment: str = "") -> str:
    parts = [comment] if comment else []
    if geo.charge is not None and geo.multiplicity is not None:
        parts.append(f"charge={geo.charge} multiplicity={geo.multiplicity}")
    lines = [str(len(geo.atoms)), " ".join(parts)]
    lines += [f"{el:<2} {x:14.8f} {y:14.8f} {z:14.8f}" for el, x, y, z in geo.atoms]
    return "\n".join(lines) + "\n"


def orca_block(geo: Geometry) -> str:
    charge = 0 if geo.charge is None else geo.charge
    mult = 1 if geo.multiplicity is None else geo.multiplicity
    lines = [f"* xyz {charge} {mult}"]
    lines += [f"{el:<2} {x:>12.6f} {y:>12.6f} {z:>12.6f}" for el, x, y, z in geo.atoms]
    lines.append("*")
    return "\n".join(lines) + "\n"


def smiles_to_geometry(smiles: str, seed: int = 42, optimize: bool = True) -> Geometry:
    """3D structure from SMILES: hydrogens added, ETKDG embedding, MMFF (else UFF)
    clean-up. Stereo marks in the SMILES (@, @@, /, \\) are respected, including
    sulfoxides. The result is a starting geometry, not a minimum of the DFT surface."""
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
    except ImportError:
        raise GeometryError("RDKit is not installed; run: pip install rdkit "
                            '(or pip install "orca-assistant[chem]")') from None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise GeometryError(f"RDKit could not read the SMILES {smiles!r}")
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    notes: list[str] = []
    if AllChem.EmbedMolecule(mol, params) < 0:
        params.useRandomCoords = True
        if AllChem.EmbedMolecule(mol, params) < 0:
            raise GeometryError("could not build a 3D structure for this SMILES")
        notes.append("embedding needed random starting coordinates")
    if optimize:
        status = AllChem.MMFFOptimizeMolecule(mol, maxIters=5000)
        if status == -1:
            AllChem.UFFOptimizeMolecule(mol, maxIters=5000)
            notes.append("no MMFF parameters for this molecule; cleaned up with UFF")
        elif status == 1:
            notes.append("the force-field clean-up did not fully converge")
    conf = mol.GetConformer()
    atoms = [(a.GetSymbol(), conf.GetAtomPosition(a.GetIdx()).x,
              conf.GetAtomPosition(a.GetIdx()).y, conf.GetAtomPosition(a.GetIdx()).z)
             for a in mol.GetAtoms()]
    charge = Chem.GetFormalCharge(mol)
    radicals = sum(a.GetNumRadicalElectrons() for a in mol.GetAtoms())
    notes.append("force-field geometry: optimise it with ORCA before using it")
    return Geometry(atoms, charge, radicals + 1, source=f"SMILES {smiles}", notes=notes)
