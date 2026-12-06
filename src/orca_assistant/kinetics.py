"""Activation parameters and Eyring rate constants from two ORCA outputs (a
reactant minimum and a transition state), each with a frequency calculation.
Standard library only.

ΔG‡ is the difference of the Gibbs free energies printed by ORCA, so it refers to
the temperature of ORCA's thermochemistry (298.15 K unless %freq Temp was changed)
and to ORCA's standard state; for a unimolecular step the standard state cancels.
Optional single points at a higher level replace the electronic part:
ΔG‡ = ΔE_sp‡ + (G_corr,TS - G_corr,R), with G_corr = G - E from the frequency runs.
"""
from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field

HARTREE_TO_KCAL = 627.5094740631
KB = 1.380649e-23          # J/K
PLANCK = 6.62607015e-34    # J s
R_KCAL = 1.987204259e-3    # kcal/(mol K)
DEFAULT_TEMPERATURE = 298.15
_RE_TEMPERATURE = re.compile(r"^\s*Temperature\s+\.\.\.\s+(\d+\.\d+)\s+K", re.M)


def eyring_rate(dg_kcal: float, temperature: float = DEFAULT_TEMPERATURE,
                kappa: float = 1.0) -> float:
    """k = kappa * (kB T / h) * exp(-ΔG‡ / R T), in 1/s."""
    if temperature <= 0:
        raise ValueError("temperature must be positive (kelvin)")
    return kappa * KB * temperature / PLANCK * math.exp(-dg_kcal / (R_KCAL * temperature))


def half_life(k: float) -> float:
    """Half-life of a first-order process, in seconds."""
    if k <= 0:
        raise ValueError("rate constant must be positive")
    return math.log(2) / k


def format_time(seconds: float) -> str:
    if seconds < 1e-9:
        return f"{seconds * 1e12:.3g} ps"
    if seconds < 1e-6:
        return f"{seconds * 1e9:.3g} ns"
    if seconds < 1e-3:
        return f"{seconds * 1e6:.3g} us"
    if seconds < 1:
        return f"{seconds * 1e3:.3g} ms"
    if seconds < 120:
        return f"{seconds:.3g} s"
    if seconds < 7200:
        return f"{seconds / 60:.3g} min"
    if seconds < 172800:
        return f"{seconds / 3600:.3g} h"
    if seconds < 86400 * 365 * 2:
        return f"{seconds / 86400:.3g} days"
    return f"{seconds / (86400 * 365.25):.3g} years"


def temperature_from_output(text: str) -> float | None:
    found = _RE_TEMPERATURE.findall(text)
    return float(found[-1]) if found else None


@dataclass
class Barrier:
    temperature_k: float
    de_kcal: float                      # electronic energy, frequency-run level
    de_zpe_kcal: float                  # electronic + zero-point energy
    dh_kcal: float
    dg_kcal: float                      # from the frequency runs
    dg_composite_kcal: float | None     # with higher-level single points, if given
    ts_imaginary_cm1: float
    k_per_s: float                      # Eyring, from the best available ΔG‡
    half_life_s: float
    enantiomerization: bool = False
    k_racemization_per_s: float | None = None
    half_life_ee_s: float | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def compute_barrier(reactant, ts, sp_reactant=None, sp_ts=None,
                    temperature: float = DEFAULT_TEMPERATURE,
                    enantiomerization: bool = False) -> Barrier:
    """`reactant`, `ts`, `sp_*` are parsed outputs (parser.ParsedOutput)."""
    for name, p in (("reactant", reactant), ("transition state", ts)):
        missing = [f for f in ("final_energy_eh", "zpe_eh", "enthalpy_eh", "gibbs_eh")
                   if getattr(p, f) is None]
        if missing:
            raise ValueError(f"the {name} output lacks {', '.join(missing)}: it needs a "
                             "finished frequency calculation (Freq)")
    if (sp_reactant is None) != (sp_ts is None):
        raise ValueError("give both single-point outputs or neither")
    notes: list[str] = []
    imag = [f for f in ts.frequencies_cm1 if f < -1.0]
    if len(imag) != 1:
        raise ValueError(f"the transition state has {len(imag)} imaginary frequencies; "
                         "exactly one is required")
    if reactant.n_imaginary:
        notes.append(f"the reactant has {reactant.n_imaginary} imaginary frequency(ies): "
                     "it is not a minimum")
    if not (reactant.terminated_normally and ts.terminated_normally):
        raise ValueError("both calculations must have terminated normally")

    k = HARTREE_TO_KCAL
    de = (ts.final_energy_eh - reactant.final_energy_eh) * k
    de_zpe = ((ts.final_energy_eh + ts.zpe_eh) - (reactant.final_energy_eh + reactant.zpe_eh)) * k
    dh = (ts.enthalpy_eh - reactant.enthalpy_eh) * k
    dg = (ts.gibbs_eh - reactant.gibbs_eh) * k
    best, composite = dg, None
    if sp_reactant is not None:
        for name, p in (("reactant", sp_reactant), ("transition state", sp_ts)):
            if p.final_energy_eh is None or not p.terminated_normally:
                raise ValueError(f"the single-point {name} output has no finished energy")
        corr_ts = ts.gibbs_eh - ts.final_energy_eh
        corr_r = reactant.gibbs_eh - reactant.final_energy_eh
        composite = ((sp_ts.final_energy_eh - sp_reactant.final_energy_eh)
                     + (corr_ts - corr_r)) * k
        best = composite
        notes.append("ΔG‡ (composite) = ΔE of the single points + the Gibbs correction of the "
                     "frequency runs")
    if best < 0:
        notes.append("ΔG‡ is negative: the transition state lies below the reactant; check the "
                     "structures")
    rate = eyring_rate(best, temperature)
    out = Barrier(temperature, de, de_zpe, dh, dg, composite, min(imag), rate,
                  half_life(rate), enantiomerization, notes=notes)
    if enantiomerization:
        out.k_racemization_per_s = 2 * rate
        out.half_life_ee_s = half_life(2 * rate)
    return out


def format_barrier(b: Barrier) -> str:
    lines = [f"temperature             : {b.temperature_k:.2f} K",
             f"TS imaginary frequency  : {b.ts_imaginary_cm1:.1f} cm-1",
             f"dE‡ (electronic)        : {b.de_kcal:8.2f} kcal/mol",
             f"dE‡ + ZPE               : {b.de_zpe_kcal:8.2f} kcal/mol",
             f"dH‡                     : {b.dh_kcal:8.2f} kcal/mol",
             f"dG‡ (frequency runs)    : {b.dg_kcal:8.2f} kcal/mol"]
    if b.dg_composite_kcal is not None:
        lines.append(f"dG‡ (with single points): {b.dg_composite_kcal:8.2f} kcal/mol  <- used below")
    lines += [f"k (Eyring, kappa = 1)   : {b.k_per_s:.3e} 1/s",
              f"half-life of the step   : {format_time(b.half_life_s)}"]
    if b.enantiomerization:
        lines += [f"racemisation rate 2k    : {b.k_racemization_per_s:.3e} 1/s",
                  f"half-life of the ee     : {format_time(b.half_life_ee_s)}"]
    lines.append("(no tunnelling correction; a unimolecular step, so the standard state cancels)")
    lines += [f"note: {n}" for n in b.notes]
    return "\n".join(lines) + "\n"
