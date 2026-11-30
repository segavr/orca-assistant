import pytest

from orca_assistant.scan import (
    ScanPoint, format_scan, interior_maximum, parse_scan, plot_scan, relative_kcal,
)

# Verbatim from a real ORCA 6.1.1 relaxed scan of the O-H bond of water (B3LYP/def2-SVP).
REAL = """
                   **** RELAXED SURFACE SCAN DONE ***
RELAXED SURFACE SCAN RESULTS
----------------------------

Column   1: NONAME

The Calculated Surface using the 'Actual Energy'
   0.80000000 -76.28231131
   0.90000000 -76.31693972
   1.00000000 -76.32089790
   1.10000000 -76.30954524
   1.20000000 -76.29102067
   1.30000000 -76.26971745
   1.40000000 -76.24780231

The Calculated Surface using the SCF energy
   0.80000000 -76.28173712
   0.90000000 -76.31636574
   1.00000000 -76.32032384
   1.10000000 -76.30896853
   1.20000000 -76.29041827
   1.30000000 -76.26899400
   1.40000000 -76.24700856


--------------------------------
"""


def test_parse_real_scan():
    pts = parse_scan(REAL)
    assert [p.value for p in pts] == [0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4]
    assert pts[2].energy_eh == -76.32089790 and pts[2].scf_energy_eh == -76.32032384


def test_relative_energies_in_kcal():
    pts = parse_scan(REAL)
    rel = relative_kcal(pts)
    assert min(rel) == 0.0 and rel[2] == 0.0
    assert rel[0] == pytest.approx((-76.28231131 + 76.32089790) * 627.5094740631)
    scf = relative_kcal(pts, "scf")
    assert scf[2] == 0.0 and scf[0] != rel[0]


def test_no_scan_in_the_output():
    assert parse_scan("ORCA TERMINATED NORMALLY\n") == []
    assert parse_scan("") == []


def test_two_dimensional_scan_is_not_misread():
    text = ("RELAXED SURFACE SCAN RESULTS\n\nThe Calculated Surface using the 'Actual Energy'\n"
            "   0.8 1.0 -76.1\n   0.9 1.0 -76.2\n")
    assert parse_scan(text) == []


def test_missing_scf_block_is_tolerated():
    text = REAL.split("The Calculated Surface using the SCF energy")[0]
    pts = parse_scan(text)
    assert len(pts) == 7 and pts[0].scf_energy_eh is None
    with pytest.raises(ValueError):
        relative_kcal(pts, "scf")


def test_a_monotonic_or_single_minimum_profile_has_no_interior_maximum():
    assert interior_maximum(parse_scan(REAL)) is None


def test_interior_maximum_is_found():
    pts = [ScanPoint(1.0, -1.0), ScanPoint(1.5, -0.9), ScanPoint(2.0, -0.95), ScanPoint(2.5, -1.2)]
    assert interior_maximum(pts) == 1
    two = pts + [ScanPoint(3.0, -0.5), ScanPoint(3.5, -1.0)]
    assert interior_maximum(two) == 4                 # the higher of two interior maxima


def test_unknown_energy_choice():
    with pytest.raises(ValueError):
        relative_kcal(parse_scan(REAL), "bogus")


def test_table_format():
    text = format_scan(parse_scan(REAL))
    lines = text.splitlines()
    assert lines[0].split() == ["coordinate", "energy", "(Eh)", "rel.", "(kcal/mol)"]
    assert "1.0000" in lines[3] and "<- lowest" in lines[3]
    assert "no interior maximum" in text and "Actual Energy" in text


def test_table_marks_the_barrier():
    pts = [ScanPoint(1.0, -1.0), ScanPoint(1.5, -0.9), ScanPoint(2.0, -0.95), ScanPoint(2.5, -1.2)]
    text = format_scan(pts)
    assert "<- interior maximum" in text and "candidate starting structure" in text


def test_csv_format():
    csv = format_scan(parse_scan(REAL), csv=True).splitlines()
    assert csv[0] == "coordinate,energy_eh,scf_energy_eh,relative_kcal_mol"
    assert csv[3].startswith("1.0,-76.3208979,-76.32032384,0.0000") and len(csv) == 8


def test_plot_writes_png(tmp_path):
    pytest.importorskip("matplotlib")
    out = plot_scan(parse_scan(REAL), tmp_path / "scan.png")
    assert out.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    with pytest.raises(ValueError):
        plot_scan(parse_scan(REAL)[:1], tmp_path / "x.png")
