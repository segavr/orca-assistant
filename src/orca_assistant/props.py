"""Properties from ORCA outputs: TD-DFT excitations, NMR shieldings, DLPNO-CCSD(T)
energies. Standard library only. Formats taken from real ORCA 6.1.1 outputs."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

_NUM = r"(-?\d+\.\d+)"
_EXC_HEADER = "ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS"
_EXC_ROW = re.compile(rf"^\s*(\S+)\s+->\s+(\S+)\s+{_NUM}\s+{_NUM}\s+{_NUM}\s+{_NUM}\b")
_NMR_HEADER = "CHEMICAL SHIELDING SUMMARY (ppm)"
_NMR_ROW = re.compile(rf"^\s*(\d+)\s+([A-Z][a-z]?)\s+{_NUM}\s+{_NUM}\s*$")
_RE_REF = re.compile(rf"^E\(0\)\s+\.\.\.\s+{_NUM}\s*$", re.M)
_RE_CORR = re.compile(rf"^Final correlation energy\s+\.\.\.\s+{_NUM}\s*$", re.M)
_RE_TOTAL = re.compile(rf"^E\(CCSD\(T\)\)\s+\.\.\.\s+{_NUM}\s*$", re.M)
HARTREE_TO_KCAL = 627.5094740631


@dataclass
class Excitation:
    from_state: str
    to_state: str
    energy_ev: float
    energy_cm1: float
    wavelength_nm: float
    fosc: float                      # oscillator strength (length gauge)


@dataclass
class Shielding:
    nucleus: int                     # 0-based, as printed by ORCA
    element: str
    isotropic_ppm: float
    anisotropy_ppm: float


@dataclass
class DlpnoEnergies:
    reference_eh: float | None       # E(0), the Hartree-Fock reference
    correlation_eh: float | None
    total_eh: float | None           # E(CCSD(T))


@dataclass
class Properties:
    excitations: list[Excitation] = field(default_factory=list)
    shieldings: list[Shielding] = field(default_factory=list)
    dlpno: DlpnoEnergies | None = None

    def empty(self) -> bool:
        return not (self.excitations or self.shieldings or self.dlpno)

    def to_dict(self) -> dict:
        return asdict(self)


def _table_after(text: str, header: str):
    i = text.rfind(header)
    return text[i:].splitlines()[1:] if i >= 0 else []


def parse_excitations(text: str) -> list[Excitation]:
    rows: list[Excitation] = []
    for line in _table_after(text, _EXC_HEADER):
        m = _EXC_ROW.match(line)
        if m:
            rows.append(Excitation(m.group(1), m.group(2), float(m.group(3)),
                                   float(m.group(4)), float(m.group(5)), float(m.group(6))))
        elif rows:
            break
    return rows


def parse_shieldings(text: str) -> list[Shielding]:
    rows: list[Shielding] = []
    for line in _table_after(text, _NMR_HEADER):
        m = _NMR_ROW.match(line)
        if m:
            rows.append(Shielding(int(m.group(1)), m.group(2), float(m.group(3)), float(m.group(4))))
        elif rows:
            break
    return rows


def parse_dlpno(text: str) -> DlpnoEnergies | None:
    ref, corr, total = _RE_REF.findall(text), _RE_CORR.findall(text), _RE_TOTAL.findall(text)
    if not (corr or total):
        return None
    last = lambda xs: float(xs[-1]) if xs else None
    return DlpnoEnergies(last(ref), last(corr), last(total))


def parse_properties(text: str) -> Properties:
    return Properties(parse_excitations(text), parse_shieldings(text), parse_dlpno(text))


def format_properties(p: Properties) -> str:
    out: list[str] = []
    if p.excitations:
        out.append("excited states (TD-DFT, electric dipole):")
        out.append(f"  {'transition':<16}{'E (eV)':>9}{'E (cm-1)':>11}{'lambda (nm)':>13}{'f_osc':>9}")
        for e in p.excitations:
            out.append(f"  {e.from_state + ' -> ' + e.to_state:<16}{e.energy_ev:9.3f}"
                       f"{e.energy_cm1:11.1f}{e.wavelength_nm:13.1f}{e.fosc:9.4f}")
        out.append("")
    if p.shieldings:
        out.append("NMR isotropic shieldings (ppm; a chemical shift needs a reference value):")
        out.append(f"  {'nucleus':<9}{'element':<9}{'isotropic':>11}{'anisotropy':>12}")
        for s in p.shieldings:
            out.append(f"  {s.nucleus:<9}{s.element:<9}{s.isotropic_ppm:11.3f}{s.anisotropy_ppm:12.3f}")
        out.append("")
    if p.dlpno:
        d = p.dlpno
        out.append("DLPNO-CCSD(T):")
        for label, v in (("reference E(0)", d.reference_eh), ("correlation energy", d.correlation_eh),
                         ("E(CCSD(T)) total", d.total_eh)):
            out.append(f"  {label:<20}{'n/a' if v is None else f'{v:.9f} Eh'}")
        out.append("")
    return "\n".join(out) if out else "no excited states, NMR shieldings or DLPNO energies found\n"
