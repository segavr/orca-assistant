from orca_assistant.diagnose import diagnose
from orca_assistant.fix import make_fix
from orca_assistant.parser import parse_output

ECHO = "|  1> ! B3LYP def2-SVP D3BJ def2/J RIJCOSX TightSCF OptTS Freq\n"


def freq_block(*values):
    rows = "\n".join(
        f"{i:6d}: {v:10.2f} cm**-1" + ("  ***imaginary mode***" if v < 0 else "")
        for i, v in enumerate([0.0] * 6 + list(values)))
    return ("VIBRATIONAL FREQUENCIES\n-----------------------\n\n"
            "Scaling factor for frequencies =  1.000000000  (already applied!)\n\n"
            + rows + "\n\n\n------------\n   ****ORCA TERMINATED NORMALLY****\n")


def test_one_imaginary_frequency_is_normal_for_a_ts_search():
    res = parse_output(ECHO + freq_block(-830.30, 1514.0, 1514.4, 3603.1))
    assert res.expects_ts and res.n_imaginary == 1 and res.problems == []
    assert res.to_dict()["problems"] == []


def test_a_ts_search_with_no_or_several_imaginary_frequencies_is_flagged():
    none = parse_output(ECHO + freq_block(1514.0, 3603.1))
    assert none.problems == ["transition-state search needs exactly 1 imaginary frequency, found 0"]
    two = parse_output(ECHO + freq_block(-830.3, -120.0, 3603.1))
    assert "found 2" in two.problems[0]


def test_a_ts_search_without_frequencies_is_not_flagged():
    res = parse_output(ECHO.replace(" Freq", "") + "   ****ORCA TERMINATED NORMALLY****\n")
    assert res.expects_ts and res.problems == []


def test_a_minimum_search_still_flags_an_imaginary_frequency():
    res = parse_output("|  1> ! B3LYP def2-SVP Opt Freq\n" + freq_block(-830.30, 1514.0))
    assert not res.expects_ts
    assert res.problems == ["1 imaginary frequency (expected 0 for a minimum, 1 for a transition state)"]


KW057 = """
Checking the keywords
The RI approximation needs an auxiliary basis set
[file orca_main/main_input_check.cpp, line 3594]: Error (ORCA_MAIN): ... aborting the run

[file orca_main/main_input_check.cpp, line 3594]: Error (ORCA_MAIN): ... aborting the run
"""


def test_unknown_orca_error_is_reported_with_its_message_not_as_truncated_output():
    (f,) = diagnose(KW057)
    assert f.code == "orca_error" and f.severity == "error"
    assert "Error (ORCA_MAIN)" in f.detail and "RI approximation" in f.detail


def test_aborting_the_run_alone_is_an_error():
    text = "[file orca_main/run.cpp, line 1557]: ORCA finished with error return - aborting the run\n"
    (f,) = diagnose(text)
    assert f.code == "orca_error" and "error return" in f.detail


def test_specific_rules_still_win_over_the_generic_error():
    text = ("[file orca_main/main_util_tools.cpp, line 754]: Error : multiplicity (2) is even and "
            "number of electrons (10) is even -> impossible\n")
    assert [f.code for f in diagnose(text)] == ["bad_multiplicity"]


def test_a_plain_truncated_output_is_still_truncated():
    assert [f.code for f in diagnose("output that just stops\nSCF ITERATIONS\n")] == ["truncated_output"]


def test_fix_reports_the_generic_error_as_not_automated():
    r = make_fix("! B3LYP RI\n* xyz 0 1\nH 0 0 0\n*\n", KW057)
    assert r.text is None and any("not automated" in s for s in r.skipped)
