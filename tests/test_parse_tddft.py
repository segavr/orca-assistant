from orca_assistant.parser import parse_output

# Verbatim lines from a real ORCA 6.1.1 TD-DFT single point of water (B3LYP/def2-SVP).
TD = """
TOTAL SCF ENERGY
Total Energy       :        -76.32107228885262 Eh           -2076.80196 eV

------------------------------------
TD-DFT/TDA EXCITED STATES (SINGLETS)
------------------------------------
STATE  1:  E=   0.279851 au      7.615 eV    61420.2 cm**-1 <S**2> =   0.000000 Mult 1
    E(tot)  =    -76.041221255 Eh
FINAL SINGLE POINT ENERGY       -76.041221255391
                             ****ORCA TERMINATED NORMALLY****
"""


def test_tddft_energy_is_the_ground_state():
    r = parse_output(TD)
    assert r.final_energy_eh == -76.32107228885262
    assert r.excited_state_energy_eh == -76.041221255391


def test_a_normal_calculation_is_unchanged():
    r = parse_output("TOTAL SCF ENERGY\nTotal Energy       :   -76.3 Eh   -1 eV\n"
                     "FINAL SINGLE POINT ENERGY       -76.3210722889\n")
    assert r.final_energy_eh == -76.3210722889 and r.excited_state_energy_eh is None


def test_an_excited_state_optimisation_is_left_alone():
    r = parse_output("GEOMETRY OPTIMIZATION CYCLE   1\n" + TD)
    assert r.final_energy_eh == -76.041221255391 and r.excited_state_energy_eh is None
