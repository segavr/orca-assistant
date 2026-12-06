import json

from orca_assistant.cli import main


def freq_out(e, zpe, h, g, freqs):
    rows = "\n".join(f"{i:6d}: {v:10.2f} cm**-1" + ("  ***imaginary mode***" if v < 0 else "")
                     for i, v in enumerate([0.0] * 6 + list(freqs)))
    return (f"FINAL SINGLE POINT ENERGY      {e}\n"
            "VIBRATIONAL FREQUENCIES\n-----------------------\n\n" + rows + "\n\n\n------------\n"
            f"Zero point energy                ...      {zpe} Eh\n"
            f"Total Enthalpy                    ...    {h} Eh\n"
            f"Final Gibbs free energy         ...    {g} Eh\n"
            "   ****ORCA TERMINATED NORMALLY****\n")


def setup(tmp_path):
    r, t = tmp_path / "r.out", tmp_path / "ts.out"
    r.write_text(freq_out(-56.47431241, 0.03401439, -56.43648729, -56.45835183, (1000.0, 1514.0)))
    t.write_text(freq_out(-56.46485857, 0.03251126, -56.42856129, -56.45071861, (-830.3, 1514.0)))
    return r, t


def test_barrier_report(tmp_path, capsys):
    r, t = setup(tmp_path)
    assert main(["barrier", str(r), str(t)]) == 0
    out = capsys.readouterr().out
    assert "dG‡ (frequency runs)    :     4.79 kcal/mol" in out
    assert "temperature not found" in out


def test_barrier_json_and_enantiomerization(tmp_path, capsys):
    r, t = setup(tmp_path)
    assert main(["barrier", str(r), str(t), "--enantiomerization", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["enantiomerization"] and abs(data["dg_kcal"] - 4.79) < 0.01


def test_barrier_errors(tmp_path, capsys):
    r, t = setup(tmp_path)
    assert main(["barrier", str(r), str(tmp_path / "none.out")]) == 3
    assert main(["barrier", str(t), str(r)]) == 1                      # reactant given as the TS
    assert "exactly one" in capsys.readouterr().err
    assert main(["barrier", str(r), str(t), "--sp-reactant", str(r)]) == 1


def test_barrier_finds_the_temperature(tmp_path, capsys):
    r, t = setup(tmp_path)
    for f in (r, t):
        f.write_text(f.read_text() + "Temperature         ...   298.15 K\n")
    assert main(["barrier", str(r), str(t)]) == 0
    out = capsys.readouterr().out
    assert "temperature             : 298.15 K" in out and "temperature not found" not in out
    t.write_text(t.read_text().replace("298.15", "350.00"))
    assert main(["barrier", str(r), str(t)]) == 1                # different temperatures
