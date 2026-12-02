import json

from orca_assistant.cli import main

NMR = """CHEMICAL SHIELDING SUMMARY (ppm)
--------------------------------


  Nucleus  Element    Isotropic     Anisotropy
  -------  -------  ------------   ------------
      0       O          345.214         31.853 
      1       H           31.745         18.722 
"""


def test_props_table_and_json(tmp_path, capsys):
    f = tmp_path / "n.out"
    f.write_text(NMR)
    assert main(["props", str(f)]) == 0
    assert "345.214" in capsys.readouterr().out
    assert main(["props", str(f), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["shieldings"][0]["element"] == "O"


def test_props_with_nothing_and_missing_file(tmp_path, capsys):
    f = tmp_path / "x.out"
    f.write_text("ORCA TERMINATED NORMALLY\n")
    assert main(["props", str(f)]) == 1
    assert main(["props", str(tmp_path / "none.out")]) == 3
