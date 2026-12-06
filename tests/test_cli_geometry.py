import pytest

from orca_assistant.cli import main

XYZ = "3\nwater\nO 0 0 0.117\nH 0 0.757 -0.469\nH 0 -0.757 -0.469\n"


def test_convert_to_block_and_xyz(tmp_path, capsys):
    f = tmp_path / "w.xyz"
    f.write_text(XYZ)
    assert main(["convert", str(f), "--block"]) == 0
    out = capsys.readouterr()
    assert out.out.splitlines()[0] == "* xyz 0 1" and "0 1 written" in out.err
    assert main(["convert", str(f)]) == 0
    assert capsys.readouterr().out.startswith("3\n")


def test_convert_errors(tmp_path, capsys):
    assert main(["convert", str(tmp_path / "none.xyz")]) == 3
    bad = tmp_path / "x.cif"
    bad.write_text("x")
    assert main(["convert", str(bad)]) == 1
    assert "unsupported format" in capsys.readouterr().err


def test_smiles_command(tmp_path, capsys):
    pytest.importorskip("rdkit")
    dest = tmp_path / "w.xyz"
    assert main(["smiles", "O", "-o", str(dest)]) == 0
    assert dest.read_text().startswith("3\n")
    assert main(["smiles", "[NH4+]", "--block"]) == 0
    assert "* xyz 1 1" in capsys.readouterr().out
    assert main(["smiles", "not a smiles"]) == 1
