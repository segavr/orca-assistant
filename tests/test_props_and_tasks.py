import pytest

from orca_assistant.inplint import lint_input
from orca_assistant.props import (
    format_properties, parse_dlpno, parse_excitations, parse_properties, parse_shieldings,
)
from orca_assistant.render import render_input
from orca_assistant.spec import CalcSpec

# Verbatim fragments from real ORCA 6.1.1 runs on water (B3LYP/def2-SVP, DLPNO-CCSD(T)/def2-SVP).
TDDFT = """
                     ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS    
-----------------------------------------------------------------------------------------------------
     Transition      Energy     Energy  Wavelength fosc(D2)      D2        DX        DY        DZ   
                      (eV)      (cm-1)    (nm)                 (au**2)    (au)      (au)      (au)  
-----------------------------------------------------------------------------------------------------
  0-1A  ->  1-1A    7.615134   61420.2   162.8   0.017951162   0.09622   0.31019   0.00000   0.00000
  0-1A  ->  2-1A    9.517158   76761.1   130.3   0.000000000   0.00000  -0.00000   0.00000   0.00000
  0-1A  ->  3-1A    9.923286   80036.7   124.9   0.085286188   0.35080  -0.00000  -0.00000  -0.59229
  0-1A  ->  4-1A   11.927552   96202.2   103.9   0.069518729   0.23790   0.00000   0.48775  -0.00000
  0-1A  ->  5-1A   14.016155  113047.9    88.5   0.300384260   0.87476  -0.00000   0.93529   0.00000

-----------------------------------------------------------------------------------------------------
                     ABSORPTION SPECTRUM VIA TRANSITION VELOCITY DIPOLE MOMENTS    
-----------------------------------------------------------------------------------------------------
"""

NMR = """
CHEMICAL SHIELDING SUMMARY (ppm)
--------------------------------


  Nucleus  Element    Isotropic     Anisotropy
  -------  -------  ------------   ------------
      0       O          345.214         31.853 
      1       H           31.745         18.722 
      2       H           31.745         18.722 


NMR shielding tensor and spin rotation calculation done in   0.0 sec 
"""

DLPNO = """
E(0)                                       ...    -75.961008949
E(CORR)(strong-pairs)                      ...     -0.210820679
E(CORR)(weak-pairs)                        ...     -0.000000744
E(CORR)(corrected)                         ...     -0.210821423
Final correlation energy                   ...     -0.213704371
E(CCSD(T))                                 ...    -76.174713321
"""

WATER = [{"element": "O", "x": 0.0, "y": 0.0, "z": 0.117},
         {"element": "H", "x": 0.0, "y": 0.757, "z": -0.469},
         {"element": "H", "x": 0.0, "y": -0.757, "z": -0.469}]


def spec(task, functional="B3LYP", basis="def2-SVP", **extra):
    return CalcSpec.model_validate({
        "molecule": {"atoms": WATER}, "task": task,
        "method": {"functional": functional, "basis": basis, "dispersion": None},
        "resources": {"nprocs": 1, "maxcore_mb": 800}, **extra})


def test_excitations_real_table():
    ex = parse_excitations(TDDFT)
    assert len(ex) == 5
    assert (ex[0].from_state, ex[0].to_state) == ("0-1A", "1-1A")
    assert ex[0].energy_ev == 7.615134 and ex[0].energy_cm1 == 61420.2
    assert ex[0].wavelength_nm == 162.8 and ex[0].fosc == 0.017951162
    assert ex[4].fosc == 0.300384260 and ex[1].fosc == 0.0


def test_excitations_stop_at_the_end_of_the_first_table():
    assert len(parse_excitations(TDDFT)) == 5      # the velocity-gauge table is not appended


def test_nmr_real_table():
    sh = parse_shieldings(NMR)
    assert [(s.nucleus, s.element) for s in sh] == [(0, "O"), (1, "H"), (2, "H")]
    assert sh[0].isotropic_ppm == 345.214 and sh[0].anisotropy_ppm == 31.853


def test_dlpno_real_energies():
    d = parse_dlpno(DLPNO)
    assert (d.reference_eh, d.correlation_eh, d.total_eh) == (-75.961008949, -0.213704371, -76.174713321)
    assert abs(d.reference_eh + d.correlation_eh - d.total_eh) < 2e-3   # (T) is the small remainder


def test_nothing_found():
    assert parse_properties("ORCA TERMINATED NORMALLY\n").empty()
    assert parse_dlpno("") is None
    assert format_properties(parse_properties("")).startswith("no excited states")


def test_format_properties():
    text = format_properties(parse_properties(TDDFT + NMR + DLPNO))
    assert "excited states" in text and "7.615" in text and "162.8" in text
    assert "NMR isotropic shieldings" in text and "345.214" in text
    assert "E(CCSD(T)) total" in text and "-76.174713321 Eh" in text


def test_tddft_input():
    out = render_input(spec("tddft", tddft={"nroots": 8}))
    assert out.splitlines()[0] == "! B3LYP def2-SVP def2/J RIJCOSX TightSCF"
    assert "%tddft NRoots 8 end" in out


def test_tddft_defaults_to_five_roots_and_rejects_stray_settings():
    assert "%tddft NRoots 5 end" in render_input(spec("tddft"))
    with pytest.raises(ValueError, match="tddft specification"):
        spec("sp", tddft={"nroots": 3})
    with pytest.raises(ValueError):
        spec("tddft", tddft={"nroots": 0})


def test_nmr_input():
    assert render_input(spec("nmr")).splitlines()[0] == "! B3LYP def2-SVP def2/J RIJCOSX TightSCF NMR"


def test_dlpno_input_matches_the_checked_one():
    first = render_input(spec("sp", functional="DLPNO-CCSD(T)")).splitlines()[0]
    assert first == "! DLPNO-CCSD(T) def2-SVP AutoAux TightPNO TightSCF"


def test_dlpno_is_single_point_only():
    with pytest.raises(ValueError, match="single points"):
        spec("opt", functional="DLPNO-CCSD(T)")


def test_check_warns_about_rejected_solvents():
    body = "%maxcore 1000\n* xyz 0 1\nH 0 0 0\nH 0 0 0.74\n*\n"
    out = lint_input("! HF def2-SVP CPCM(furan)\n" + body)
    assert [i.code for i in out] == ["rejected_solvent"] and "furan" in out[0].message
    assert lint_input("! HF def2-SVP CPCM(water)\n" + body) == []
