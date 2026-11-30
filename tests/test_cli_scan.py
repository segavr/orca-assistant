import pytest

from orca_assistant.cli import main
from test_scan import REAL


def write(tmp_path, text=REAL):
    f = tmp_path / "scan.out"
    f.write_text(text)
    return f


def test_scan_table(tmp_path, capsys):
    assert main(["scan", str(write(tmp_path))]) == 0
    out = capsys.readouterr().out
    assert "<- lowest" in out and "no interior maximum" in out


def test_scan_csv_and_scf_column(tmp_path, capsys):
    assert main(["scan", str(write(tmp_path)), "--csv", "--energy", "scf"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("coordinate,") and len(lines) == 8


def test_scan_without_results_and_missing_file(tmp_path, capsys):
    assert main(["scan", str(write(tmp_path, "ORCA TERMINATED NORMALLY\n"))]) == 1
    assert "no relaxed surface scan" in capsys.readouterr().err
    assert main(["scan", str(tmp_path / "none.out")]) == 3


def test_plot_scan(tmp_path):
    pytest.importorskip("matplotlib")
    dest = tmp_path / "s.png"
    assert main(["plot", "scan", str(write(tmp_path)), "-o", str(dest)]) == 0
    assert dest.read_bytes().startswith(b"\x89PNG")


def test_plot_scan_without_data(tmp_path, capsys):
    pytest.importorskip("matplotlib")
    assert main(["plot", "scan", str(write(tmp_path, "nothing\n"))]) == 1
    assert "at least 2" in capsys.readouterr().err
