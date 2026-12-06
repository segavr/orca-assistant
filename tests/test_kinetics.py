import math
from types import SimpleNamespace

import pytest

from orca_assistant.kinetics import (
    compute_barrier, eyring_rate, format_barrier, format_time, half_life, temperature_from_output,
)


def out(e, zpe, h, g, freqs=(1514.0, 3603.1), ok=True):
    return SimpleNamespace(final_energy_eh=e, zpe_eh=zpe, enthalpy_eh=h, gibbs_eh=g,
                           frequencies_cm1=list(freqs), n_imaginary=sum(f < -1 for f in freqs),
                           terminated_normally=ok)


# Real values from ORCA 6.1.1 (NH3 inversion, B3LYP-D3BJ/def2-SVP): minimum and transition state.
NH3_MIN = out(-56.47431241, 0.03401439, -56.43648729, -56.45835183, freqs=(1000.0, 1514.0))
NH3_TS = out(-56.46485857, 0.03251126, -56.42856129, -56.45071861, freqs=(-830.3, 1514.0, 3603.1))


def test_eyring_reference_values():
    assert eyring_rate(0.0) == pytest.approx(6.2124e12, rel=1e-4)          # kB T / h
    assert eyring_rate(4.79) == pytest.approx(1.915e9, rel=2e-3)
    assert eyring_rate(20.0) == pytest.approx(0.013588, rel=2e-3)
    assert eyring_rate(40.0) == pytest.approx(2.972e-17, rel=5e-3)
    assert eyring_rate(20.0, kappa=0.5) == pytest.approx(0.5 * eyring_rate(20.0))


def test_eyring_temperature_dependence_and_validation():
    assert eyring_rate(20.0, 350.0) > eyring_rate(20.0, 298.15)
    with pytest.raises(ValueError):
        eyring_rate(10.0, 0.0)


def test_half_life_and_time_format():
    assert half_life(math.log(2)) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        half_life(0.0)
    assert format_time(2e-4) == "200 us" and format_time(0.5) == "500 ms"
    assert format_time(30) == "30 s" and format_time(600) == "10 min"
    assert format_time(7200 * 2) == "4 h" and format_time(86400 * 10) == "10 days"
    assert format_time(86400 * 365.25 * 5) == "5 years"


def test_ammonia_inversion_barrier_matches_the_table_of_the_real_run():
    b = compute_barrier(NH3_MIN, NH3_TS)
    assert b.de_kcal == pytest.approx(5.93, abs=0.005)       # the 'table' command showed 5.93
    assert b.dg_kcal == pytest.approx(4.79, abs=0.005)       # and 4.79
    assert b.de_zpe_kcal == pytest.approx(5.93 - 0.00150313 * 627.5095, abs=0.005)
    assert b.dh_kcal == pytest.approx(0.00792600 * 627.5095, abs=0.005)
    assert b.ts_imaginary_cm1 == -830.3 and b.dg_composite_kcal is None
    assert b.k_per_s == pytest.approx(1.915e9, rel=3e-3)
    assert not b.enantiomerization and b.k_racemization_per_s is None


def test_enantiomerization_doubles_the_rate_of_the_ee_decay():
    b = compute_barrier(NH3_MIN, NH3_TS, enantiomerization=True)
    assert b.k_racemization_per_s == pytest.approx(2 * b.k_per_s)
    assert b.half_life_ee_s == pytest.approx(b.half_life_s / 2)


def test_single_point_correction_replaces_the_electronic_part():
    sp_r = SimpleNamespace(final_energy_eh=-56.60, terminated_normally=True)
    sp_ts = SimpleNamespace(final_energy_eh=-56.59, terminated_normally=True)    # 0.010 Eh higher
    b = compute_barrier(NH3_MIN, NH3_TS, sp_r, sp_ts)
    corr = ((NH3_TS.gibbs_eh - NH3_TS.final_energy_eh) - (NH3_MIN.gibbs_eh - NH3_MIN.final_energy_eh))
    assert b.dg_composite_kcal == pytest.approx((0.010 + corr) * 627.5094740631, abs=1e-6)
    assert b.k_per_s == pytest.approx(
        eyring_rate(b.dg_composite_kcal), rel=1e-12) and b.dg_kcal == pytest.approx(4.79, abs=0.005)
    assert any("composite" in n for n in b.notes)


def test_incomplete_input_is_refused():
    with pytest.raises(ValueError, match="Freq"):
        compute_barrier(out(-1.0, None, None, None), NH3_TS)
    with pytest.raises(ValueError, match="exactly one"):
        compute_barrier(NH3_MIN, out(-56.4, 0.03, -56.4, -56.4, freqs=(1514.0, 3603.1)))
    with pytest.raises(ValueError, match="exactly one"):
        compute_barrier(NH3_MIN, out(-56.4, 0.03, -56.4, -56.4, freqs=(-830.0, -50.0, 3603.1)))
    with pytest.raises(ValueError, match="terminated normally"):
        compute_barrier(NH3_MIN, out(-56.4, 0.03, -56.4, -56.4, freqs=(-830.0, 3603.1), ok=False))
    with pytest.raises(ValueError, match="both single-point"):
        compute_barrier(NH3_MIN, NH3_TS, sp_reactant=SimpleNamespace(final_energy_eh=-1.0, terminated_normally=True))


def test_warnings_for_odd_results():
    bad_min = out(-56.47431241, 0.034, -56.436, -56.458, freqs=(-50.0, 1514.0))
    assert any("not a minimum" in n for n in compute_barrier(bad_min, NH3_TS).notes)
    low_ts = out(-56.50, 0.0325, -56.43, -56.46, freqs=(-830.3, 1514.0))
    assert any("negative" in n for n in compute_barrier(NH3_MIN, low_ts).notes)


def test_temperature_is_read_from_the_output_when_printed():
    assert temperature_from_output("Temperature         ...    298.15 K\n") == 298.15
    assert temperature_from_output("nothing\n") is None


def test_report_text():
    text = format_barrier(compute_barrier(NH3_MIN, NH3_TS, enantiomerization=True))
    assert "dG‡ (frequency runs)    :     4.79 kcal/mol" in text
    assert "k (Eyring, kappa = 1)   : 1.9" in text and "racemisation rate 2k" in text
    assert "no tunnelling correction" in text


def test_format_time_small_values():
    assert format_time(3.62e-10) == "362 ps" and format_time(4.5e-8) == "45 ns"
