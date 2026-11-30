"""Relaxed surface scan results from an ORCA output. Standard library only
(matplotlib is imported only when a plot is drawn).

Format taken from a real ORCA 6.1.1 scan with one coordinate: after the line
'RELAXED SURFACE SCAN RESULTS' ORCA prints two blocks, "The Calculated Surface
using the 'Actual Energy'" and "The Calculated Surface using the SCF energy",
each with rows "<coordinate> <energy in Eh>". Scans over two or more
coordinates have more columns and are not supported.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path

HARTREE_TO_KCAL = 627.5094740631
_ROW = re.compile(r"^\s*(-?\d+\.\d+)\s+(-?\d+\.\d+)\s*$")
_ACTUAL = "The Calculated Surface using the 'Actual Energy'"
_SCF = "The Calculated Surface using the SCF energy"


@dataclass
class ScanPoint:
    value: float                       # bond length (A) or angle (degrees)
    energy_eh: float                   # 'Actual Energy'
    scf_energy_eh: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _block(text: str, title: str) -> list[tuple[float, float]]:
    i = text.find(title)
    if i < 0:
        return []
    rows: list[tuple[float, float]] = []
    for line in text[i:].splitlines()[1:]:
        m = _ROW.match(line)
        if m:
            rows.append((float(m.group(1)), float(m.group(2))))
        elif rows:
            break
    return rows


def parse_scan(text: str) -> list[ScanPoint]:
    idx = text.rfind("RELAXED SURFACE SCAN RESULTS")
    if idx < 0:
        return []
    tail = text[idx:]
    actual = _block(tail, _ACTUAL)
    scf = dict(_block(tail, _SCF))
    return [ScanPoint(x, e, scf.get(x)) for x, e in actual]


def _energies(points: list[ScanPoint], energy: str) -> list[float]:
    if energy not in ("actual", "scf"):
        raise ValueError("energy must be 'actual' or 'scf'")
    if energy == "scf":
        if any(p.scf_energy_eh is None for p in points):
            raise ValueError("no SCF-energy column for every point")
        return [p.scf_energy_eh for p in points]
    return [p.energy_eh for p in points]


def relative_kcal(points: list[ScanPoint], energy: str = "actual") -> list[float]:
    e = _energies(points, energy)
    lo = min(e)
    return [(v - lo) * HARTREE_TO_KCAL for v in e]


def interior_maximum(points: list[ScanPoint], energy: str = "actual") -> int | None:
    """Index of the highest interior point that is above both neighbours (a
    candidate starting structure for a transition-state search), else None."""
    e = _energies(points, energy)
    best = None
    for i in range(1, len(e) - 1):
        if e[i] > e[i - 1] and e[i] > e[i + 1] and (best is None or e[i] > e[best]):
            best = i
    return best


def format_scan(points: list[ScanPoint], energy: str = "actual", csv: bool = False) -> str:
    rel = relative_kcal(points, energy)
    if csv:
        lines = ["coordinate,energy_eh,scf_energy_eh,relative_kcal_mol"]
        for p, r in zip(points, rel):
            lines.append(f"{p.value},{p.energy_eh},{'' if p.scf_energy_eh is None else p.scf_energy_eh},{r:.4f}")
        return "\n".join(lines) + "\n"
    lo = rel.index(0.0)
    peak = interior_maximum(points, energy)
    lines = [f"{'coordinate':>11}  {'energy (Eh)':>14}  {'rel. (kcal/mol)':>15}"]
    for i, (p, r) in enumerate(zip(points, rel)):
        mark = "  <- lowest" if i == lo else ("  <- interior maximum" if i == peak else "")
        lines.append(f"{p.value:11.4f}  {p.energy_eh:14.8f}  {r:15.2f}{mark}")
    lines.append("")
    lines.append(f"energy column: {'Actual Energy' if energy == 'actual' else 'SCF energy'}")
    if peak is not None:
        lines.append(f"interior maximum at {points[peak].value:.4f}: a candidate starting "
                     "structure for a transition-state search (optimise it with OptTS)")
    else:
        lines.append("no interior maximum: the profile has no barrier in this range")
    return "\n".join(lines) + "\n"


def plot_scan(points: list[ScanPoint], path: Path, energy: str = "actual") -> Path:
    if len(points) < 2:
        raise ValueError("need at least 2 scan points to plot")
    from .plot import _pyplot
    rel = relative_kcal(points, energy)
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(6, 4))
    xs = [p.value for p in points]
    ax.plot(xs, rel, marker="o")
    peak = interior_maximum(points, energy)
    if peak is not None:
        ax.annotate("interior maximum", (xs[peak], rel[peak]), textcoords="offset points",
                    xytext=(0, 8), ha="center")
    ax.set_xlabel("scan coordinate (angstrom or degrees)")
    ax.set_ylabel("relative energy, kcal/mol")
    ax.set_title("Relaxed surface scan")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return Path(path)
