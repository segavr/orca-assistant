from orca_assistant.fix import make_fix
from orca_assistant.inplint import lint_input
from orca_assistant.render import render_input
from orca_assistant.spec import CalcSpec

WATER = [{"element": "O", "x": 0.0, "y": 0.0, "z": 0.117},
         {"element": "H", "x": 0.0, "y": 0.757, "z": -0.469},
         {"element": "H", "x": 0.0, "y": -0.757, "z": -0.469}]


def spec(functional, dispersion=None):
    return CalcSpec.model_validate({
        "molecule": {"atoms": WATER}, "task": "sp",
        "method": {"functional": functional, "basis": "def2-SVP", "dispersion": dispersion}})


def test_m06_2x_is_written_with_the_name_orca_accepts():
    assert render_input(spec("M06-2X")).splitlines()[0] == "! M062X def2-SVP def2/J RIJCOSX TightSCF"
    assert render_input(spec("m06-2x")).splitlines()[0].startswith("! M062X ")


def test_m062x_is_a_hybrid_too():
    assert "RIJCOSX" in render_input(spec("M062X")).splitlines()[0]


def test_other_names_are_unchanged():
    assert render_input(spec("wB97X-D3BJ")).splitlines()[0].startswith("! wB97X-D3BJ def2-SVP")


def test_check_names_the_accepted_spelling():
    inp = "! M06-2X def2-SVP\n%maxcore 1000\n* xyz 0 1\nH 0 0 0\nH 0 0 0.74\n*\n"
    (i,) = lint_input(inp)
    assert i.code == "rejected_name" and "M062X" in i.message


def test_fix_suggests_the_accepted_spelling():
    out = ("            !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n"
           "                                 INPUT ERROR\n"
           "            UNRECOGNIZED OR DUPLICATED KEYWORD(S) IN SIMPLE INPUT LINE\n"
           "              M06-2X \n"
           "            !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n")
    r = make_fix("! M06-2X def2-SVP\n* xyz 0 1\nH 0 0 0\n*\n", out)
    assert any("did you mean M062X" in s for s in r.skipped)
