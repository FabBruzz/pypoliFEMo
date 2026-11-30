"""Run the Jeffcott CDB stationary-frame, gyroscopic Campbell sweep.

Run from ``pythonport`` after installing the package (for example,
``pip install -e .``)::

    python examples/ansys/Jeffcott_Campbell.py

The companion ``Jeffcott_Campbell.inp`` uses the same mesh, two named CDB
constraint components, 0--6000 RPM range, 200 RPM increment, and 20 modes.
Only the stationary-frame gyroscopic matrix is included; prestress,
centrifugal-stiffening, and rotating-frame Coriolis terms are excluded.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import re

import numpy as np

from pypolifemo import AnalysisModel, CampbellSpec, export_result, run_analysis
from pypolifemo.io import read_ansys_deck


RPM_MAX = 6000.0
RPM_STEP = 200.0
MODE_COUNT = 20


def _component_node_ids(cdb_path: Path, component: str) -> np.ndarray:
    """Return node IDs from one ANSYS ``CMBLOCK`` compressed node component."""
    lines = cdb_path.read_text(encoding="utf-8", errors="replace").splitlines()
    marker = f"CMBLOCK,{component},NODE,".upper()
    start = next(
        (index for index, line in enumerate(lines) if line.upper().startswith(marker)),
        None,
    )
    if start is None:
        raise ValueError(f"Node component {component!r} is absent from {cdb_path}.")

    integer_lines: list[str] = []
    for line in lines[start + 1 :]:
        text = line.strip()
        if not text:
            break
        if text.startswith("("):
            continue
        if re.match(r"^[A-Za-z!/].*", text):
            break
        integer_lines.append(text)

    tokens = [int(value) for line in integer_lines for value in line.split()]
    if not tokens:
        raise ValueError(f"Node component {component!r} has no node IDs.")

    ids: list[int] = []
    previous: int | None = None
    for token in tokens:
        if token >= 0:
            ids.append(token)
            previous = token
        elif previous is None:
            raise ValueError(f"Malformed compressed CMBLOCK for {component!r}.")
        else:
            ids.extend(range(previous + 1, -token + 1))
            previous = -token
    return np.asarray(ids, dtype=int)


def _fixed_dofs(
    node_ids: np.ndarray,
    constraint_1: np.ndarray,
    constraint_2: np.ndarray,
) -> np.ndarray:
    """Map the APDL simply-supported end conditions to zero-based DOFs."""
    row = {int(node_id): index for index, node_id in enumerate(node_ids)}
    missing = sorted(set(constraint_1).union(constraint_2).difference(row))
    if missing:
        raise ValueError(
            f"CDB constraint nodes missing from imported mesh: {missing[:8]}."
        )

    fixed = []
    for node_id in constraint_1:
        base = 3 * row[int(node_id)]
        fixed.extend((base, base + 1, base + 2))  # UX, UY, UZ
    for node_id in constraint_2:
        base = 3 * row[int(node_id)]
        fixed.extend((base, base + 1))  # UX, UY
    return np.unique(np.asarray(fixed, dtype=int))


def main() -> None:
    """Import Jeffcott.cdb, solve, and write portable Campbell results."""
    here = Path(__file__).resolve().parent
    cdb_path = here / "Jeffcott.cdb"
    output = here / "results"
    output.mkdir(exist_ok=True)

    deck = read_ansys_deck(cdb_path)
    constraint_1 = _component_node_ids(cdb_path, "constraint_1")
    constraint_2 = _component_node_ids(cdb_path, "constraint_2")
    fixed_dofs = _fixed_dofs(deck.nodes[:, 0].astype(int), constraint_1, constraint_2)

    speeds_rpm = np.arange(0.0, RPM_MAX + RPM_STEP, RPM_STEP)
    speeds_rad_s = speeds_rpm * (2.0 * np.pi / 60.0)
    # The CDB reader labels every solid family.  The assembler only accepts
    # ``element_types`` when shell cards are present, so keep its solid
    # auto-detection path for this all-SOLID185 mesh.
    model = replace(AnalysisModel.from_deck(deck), element_types=None)
    result = run_analysis(
        model,
        CampbellSpec(
            "Jeffcott_pypolifemo_campbell",
            speeds_rad_s,
            MODE_COUNT,
            "stationary",
            False,
            fixed_dofs,
            normalization="mass",
            synchronous_orders=(1.0,),
            include_coriolis=False,
        ),
    )
    export_result(result, output)

    rows = np.column_stack(
        (
            np.repeat(speeds_rpm, MODE_COUNT),
            np.repeat(speeds_rad_s, MODE_COUNT),
            np.tile(np.arange(1, MODE_COUNT + 1), speeds_rad_s.size),
            result.frequencies.ravel(),
            result.growth_rate.ravel(),
            np.imag(result.eigenvalues).ravel(),
        )
    )
    csv_path = output / "Jeffcott_pypolifemo_frequencies.csv"
    np.savetxt(
        csv_path,
        rows,
        delimiter=",",
        header=(
            "spin_rpm,spin_rad_s,mode,freq_hz,"
            "growth_rate_per_s,eigenfrequency_rad_s"
        ),
        comments="",
    )
    print(
        f"Wrote {csv_path} plus {result.name}.npz/.json "
        f"({constraint_1.size} + {constraint_2.size} support nodes; "
        f"{fixed_dofs.size} fixed DOFs)."
    )


if __name__ == "__main__":
    main()
