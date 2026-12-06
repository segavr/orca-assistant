import math
import sys

import pytest

from orca_assistant.geometry import (
    GeometryError, orca_block, read_geometry, read_inp, read_mol, read_out, read_pdb,
    read_xyz, smiles_to_geometry, to_xyz,
)

XYZ = """3
water
O   0.000000   0.000000   0.117000
H   0.000000   0.757000  -0.469000
H   0.000000  -0.757000  -0.469000
"""

MOL = """water
  test

  3  2  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.1173 O   0  0  0  0  0  0  0  0  0  0  0  0
    0.0000    0.7572   -0.4692 H   0  0  0  0  0  0  0  0  0  0  0  0
    0.0000   -0.7572   -0.4692 H   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0
  1  3  1  0
M  END
"""


def pdb_line(i, name, x, y, z, el):
    return (f"ATOM  {i:5d} {name:<4s} HOH A   1    {x:8.3f}{y:8.3f}{z:8.3f}"
            f"  1.00  0.00          {el:>2s}")


PDB = "\n".join([pdb_line(1, " O", 0, 0, 0.117, "O"), pdb_line(2, " H1", 0, 0.757, -0.469, "H"),
                 pdb_line(3, " H2", 0, -0.757, -0.469, "H"), "ENDMDL",
                 pdb_line(4, " O", 9, 9, 9, "O")])

INP = "! B3LYP def2-SVP\n%maxcore 500\n* xyz 1 2\nO 0.0 0.0 0.117\nH 0.0 0.757 -0.469\n*\n"

OUT = ("CARTESIAN COORDINATES (ANGSTROEM)\n---------------------------------\n"
       "  O      0.000000    0.000000    0.117000\n  H      0.000000    0.757000   -0.469000\n\n"
       "CARTESIAN COORDINATES (ANGSTROEM)\n---------------------------------\n"
       "  O      0.000000    0.000000    0.120662\n  H      0.000000    0.762889   -0.470831\n\n")


def test_read_xyz():
    g = read_xyz(XYZ)
    assert [a[0] for a in g.atoms] == ["O", "H", "H"] and g.atoms[1][2] == 0.757
    assert g.charge is None and g.multiplicity is None


def test_xyz_comment_can_carry_charge_and_multiplicity():
    g = read_xyz("1\nH atom charge=0 multiplicity=2\nH 0 0 0\n")
    assert (g.charge, g.multiplicity) == (0, 2)


@pytest.mark.parametrize("text", ["", "water\n", "3\nx\nO 0 0 0\n", "1\nx\nO 0 0\n", "1\nx\nXx 0 0 0\n"])
def test_bad_xyz(text):
    with pytest.raises(GeometryError):
        read_xyz(text)


def test_read_mol_and_charges():
    g = read_mol(MOL)
    assert len(g.atoms) == 3 and g.atoms[0][0] == "O" and g.charge == 0
    charged = MOL.replace("M  END", "M  CHG  2   1  -1   2   1\nM  END")
    assert read_mol(charged).charge == 0
    assert read_mol(MOL.replace("M  END", "M  CHG  1   1   1\nM  END")).charge == 1
    with pytest.raises(GeometryError, match="V3000"):
        read_mol(MOL.replace("V2000", "V3000"))


def test_read_pdb_first_model_only():
    g = read_pdb(PDB)
    assert [a[0] for a in g.atoms] == ["O", "H", "H"] and g.atoms[0][3] == 0.117
    with pytest.raises(GeometryError):
        read_pdb("REMARK nothing\n")


def test_read_inp_and_out():
    g = read_inp(INP)
    assert (g.charge, g.multiplicity, len(g.atoms)) == (1, 2, 2)
    last = read_out(OUT)
    assert last.atoms[0][3] == 0.120662 and last.charge is None
    with pytest.raises(GeometryError):
        read_inp("! B3LYP\n")
    with pytest.raises(GeometryError):
        read_out("nothing here\n")


def test_read_geometry_by_extension(tmp_path):
    (tmp_path / "w.xyz").write_text(XYZ)
    (tmp_path / "w.SDF").write_text(MOL + "$$$$\n")
    assert len(read_geometry(tmp_path / "w.xyz").atoms) == 3
    assert read_geometry(tmp_path / "w.SDF").source == "w.SDF"
    (tmp_path / "w.cif").write_text("x")
    with pytest.raises(GeometryError, match="unsupported format"):
        read_geometry(tmp_path / "w.cif")


def test_write_xyz_roundtrip_and_block():
    g = read_inp(INP)
    text = to_xyz(g, "from test")
    again = read_xyz(text)
    assert len(again.atoms) == 2 and again.atoms[0][0] == "O"
    assert (again.charge, again.multiplicity) == (1, 2)
    assert text.splitlines()[1] == "from test charge=1 multiplicity=2"
    block = orca_block(g).splitlines()
    assert block[0] == "* xyz 1 2" and block[-1] == "*" and block[1].startswith("O ")
    assert orca_block(read_xyz(XYZ)).splitlines()[0] == "* xyz 0 1"      # unknown: neutral singlet


# ---- SMILES (needs RDKit) --------------------------------------------------------------

rdkit = pytest.importorskip("rdkit")


def symbols(g):
    return sorted(a[0] for a in g.atoms)


def dist(a, b):
    return math.dist(a[1:], b[1:])


def test_small_molecules():
    w = smiles_to_geometry("O")
    assert symbols(w) == ["H", "H", "O"] and (w.charge, w.multiplicity) == (0, 1)
    o, h1, h2 = sorted(w.atoms, key=lambda a: a[0] != "O")
    assert 0.9 < dist(o, h1) < 1.05 and 0.9 < dist(o, h2) < 1.05
    assert symbols(smiles_to_geometry("C")) == ["C", "H", "H", "H", "H"]
    assert len(smiles_to_geometry("CS(C)=O").atoms) == 10          # DMSO, C2H6OS


def test_charge_and_multiplicity_come_from_the_smiles():
    ion = smiles_to_geometry("[NH4+]")
    assert (ion.charge, ion.multiplicity) == (1, 1)
    radical = smiles_to_geometry("[CH3]")
    assert (radical.charge, radical.multiplicity) == (0, 2)
    assert smiles_to_geometry("[OH-]").charge == -1


def test_same_seed_same_structure_and_notes():
    a, b = smiles_to_geometry("CCO", seed=7), smiles_to_geometry("CCO", seed=7)
    assert a.atoms == b.atoms
    assert any("optimise it with ORCA" in n for n in a.notes)


def test_no_optimisation_option():
    raw = smiles_to_geometry("CCO", optimize=False)
    assert len(raw.atoms) == 9


def signed_volume(g):
    """Handedness of the three substituents (O, CH3, aryl C) around the sulfoxide sulfur."""
    atoms = g.atoms
    s = next(a for a in atoms if a[0] == "S")
    near = [a for a in atoms if a is not s and dist(a, s) < 2.0]
    oxygen = next(a for a in near if a[0] == "O")
    carbons = [a for a in near if a[0] == "C"]
    methyl = next(c for c in carbons if sum(1 for h in atoms if h[0] == "H" and dist(h, c) < 1.25) == 3)
    aryl = next(c for c in carbons if c is not methyl)
    v = [[p - q for p, q in zip(x[1:], s[1:])] for x in (oxygen, methyl, aryl)]
    (a, b, c) = v
    return (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
            + a[2] * (b[0] * c[1] - b[1] * c[0]))


def test_sulfoxide_enantiomers_are_mirror_images():
    r = smiles_to_geometry("C[S@](=O)c1ccccc1")
    s = smiles_to_geometry("C[S@@](=O)c1ccccc1")
    assert len(r.atoms) == len(s.atoms) == 17
    assert signed_volume(r) * signed_volume(s) < 0
    assert abs(signed_volume(r)) > 0.5


def test_bad_smiles():
    with pytest.raises(GeometryError, match="could not read"):
        smiles_to_geometry("this is not a smiles")


def test_missing_rdkit_gives_an_install_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "rdkit", None)
    with pytest.raises(GeometryError, match="pip install rdkit"):
        smiles_to_geometry("O")
