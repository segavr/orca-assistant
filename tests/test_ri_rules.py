import pytest

from orca_assistant.diagnose import diagnose
from orca_assistant.fix import make_fix
from orca_assistant.inplint import lint_input
from orca_assistant.render import render_input
from orca_assistant.spec import CalcSpec

# Verbatim from a real ORCA 6.1.1 run of "! B3LYP def2-SVP RI" (no exchange treatment).
REAL = """
Error: RI is on but the HF exchange must be handled somehow
Use one of the keywords
     RIJDX  : treat the HF exchange exactly (equals RIJONX)
     RIJCOSX: treat the HF exchange by chain-of-spheres
     RIJK   : treat Coulomb and exchange both by RI


[file orca_main/main_input_check.cpp, line 3594]: Error (ORCA_MAIN): ... aborting the run

[file orca_main/main_input_check.cpp, line 3594]: Error (ORCA_MAIN): ... aborting the run
"""

WATER = [{"element": "O", "x": 0.0, "y": 0.0, "z": 0.117},
         {"element": "H", "x": 0.0, "y": 0.757, "z": -0.469},
         {"element": "H", "x": 0.0, "y": -0.757, "z": -0.469}]
# Results of a real ORCA 6.1.1 check: every one of these ran with RIJCOSX.
HYBRIDS = ["B3LYP", "PBE0", "B3PW91", "X3LYP", "PW6B95", "M06", "M062X", "wB97X", "wB97",
           "CAM-B3LYP", "TPSSh", "wB97X-D3"]
PURE = ["PBE", "BP86", "BLYP", "TPSS", "r2SCAN"]


def bang(functional, basis="def2-SVP"):
    spec = CalcSpec.model_validate({
        "molecule": {"atoms": WATER}, "task": "sp",
        "method": {"functional": functional, "basis": basis, "dispersion": None}})
    return render_input(spec).splitlines()[0]


@pytest.mark.parametrize("f", HYBRIDS)
def test_every_checked_hybrid_gets_rijcosx(f):
    line = bang(f).split()
    assert "RIJCOSX" in line and "RI" not in line


@pytest.mark.parametrize("f", PURE)
def test_checked_pure_functionals_keep_plain_ri(f):
    line = bang(f).split()
    assert "RI" in line and "RIJCOSX" not in line


def test_an_unknown_functional_gets_the_safe_choice():
    assert "RIJCOSX" in bang("SomeNewHybrid").split()


def test_composite_methods_get_neither():
    line = bang("r2SCAN-3c", basis=None).split()
    assert "RI" not in line and "RIJCOSX" not in line


def test_diagnose_knows_the_error():
    (f,) = diagnose(REAL)
    assert f.code == "ri_needs_exchange" and f.severity == "error"
    assert f.detail == "RI is on but the HF exchange must be handled somehow"
    assert "RIJCOSX" in f.suggestion


def test_fix_replaces_only_the_standalone_ri_keyword():
    inp = "! B3LYP def2-SVP def2/J RI TightSCF\n%maxcore 500\n* xyz 0 1\nH 0 0 0\nH 0 0 0.74\n*\n"
    r = make_fix(inp, REAL)
    assert r.text.splitlines()[0] == "! B3LYP def2-SVP def2/J RIJCOSX TightSCF"
    assert r.changes == ["! line: RI -> RIJCOSX"] and "%maxcore 500" in r.text


def test_fix_does_not_touch_other_keywords_containing_ri():
    inp = "! B3LYP RI-MP2 def2/J RIJCOSX RI\n* xyz 0 1\nH 0 0 0\n*\n"
    assert make_fix(inp, REAL).text.splitlines()[0] == "! B3LYP RI-MP2 def2/J RIJCOSX RIJCOSX"


def test_fix_without_a_ri_keyword():
    r = make_fix("! B3LYP def2-SVP\n* xyz 0 1\nH 0 0 0\n*\n", REAL)
    assert r.text is None and any("no standalone RI" in s for s in r.skipped)


def codes(inp):
    return [i.code for i in lint_input(inp) if i.code != "no_maxcore"]


def test_check_warns_before_running():
    body = "* xyz 0 1\nH 0 0 0\nH 0 0 0.74\n*\n"
    assert "ri_needs_exchange" in codes("! B3LYP def2-SVP def2/J RI\n" + body)
    assert "ri_needs_exchange" not in codes("! B3LYP def2-SVP def2/J RIJCOSX\n" + body)
    assert "ri_needs_exchange" not in codes("! B3LYP def2-SVP def2/J RIJK RI\n" + body)
    assert "ri_needs_exchange" not in codes("! PBE def2-SVP def2/J RI\n" + body)
