"""Create the RBE3-supported Nelson rotor BDF from the RBE2 reference deck.

The generated model deliberately leaves the two original bearing-centre GRID
points (100001 and 200001) free.  Each is a weighted RBE3 reference for the
outermost node ring, and is connected to a new, coincident SPC-grounded GRID
point through translational CELAS2 bearing springs.  CDAMP2 terms reproduce
the optional transverse bearing damping from the Nastran reference.

Run from ``pythonport``::

    python examples/nastran/create_nelson_rbe3_deck.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from pypolifemo.io import read_structural_bdf


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "Nelson_rbe2.bdf"
DEFAULT_OUTPUT = HERE / "Nelson_rbe3.bdf"
MATERIAL = (210_000.0, 0.30, 7.85e-9)
BEARINGS = (
    # RBE3 ID, reference GRID, grounded virtual GRID, active spring DOFs.
    (23000, 100001, 300001, (1, 2, 3)),
    (23001, 200001, 400001, (1, 2)),
)
BEARING_STIFFNESS = 4.378e7
BEARING_DAMPING = 2627.0


def _outer_ring_nodes(deck, reference_node: int) -> tuple[int, ...]:
    """Return the outermost-radius nodes of the original RBE2 ring."""
    rbe2 = next(item for item in deck.connections.rbe2
                if item.master_node == reference_node)
    coordinates = {
        int(row[0]): row[1:4]
        for row in deck.nodes
    }
    radii = np.asarray([
        np.hypot(coordinates[node][0], coordinates[node][1])
        for node in rbe2.dependent_nodes
    ])
    # The innermost next ring is at 8.467 while the rim is at 12.700.  A
    # relative criterion tolerates the small coordinate rounding in the BDF.
    selected = [
        int(node)
        for node, radius in zip(rbe2.dependent_nodes, radii, strict=True)
        if radius >= 0.95 * radii.max()
    ]
    if len(selected) != 60:
        raise ValueError(
            f"Expected 60 outer-ring nodes at bearing {reference_node}; "
            f"found {len(selected)}."
        )
    return tuple(selected)


def _rbe3_lines(eid: int, reference: int, nodes: tuple[int, ...]) -> list[str]:
    """Write one free-field RBE3 with one all-DOF weighted node group."""
    fields = ["RBE3", str(eid), str(reference), "123456", "1.0", "123456"]
    fields.extend(str(node) for node in nodes)
    lines = [",".join(fields[:9])]
    for start in range(9, len(fields), 8):
        lines.append("+," + ",".join(fields[start : start + 8]))
    return lines


def _without_original_bearing_constraints(source: Path) -> list[str]:
    """Remove the replaced RBE2 cards and their old-master SPC cards."""
    lines = source.read_text(encoding="utf-8").splitlines()
    result: list[str] = []
    skipping = False
    replacements = {100001, 200001}
    for line in lines:
        if skipping:
            if line.lstrip().startswith("+"):
                continue
            skipping = False
        if line.startswith("RBE2"):
            fields = line.split()
            if len(fields) >= 3 and int(fields[2]) in replacements:
                skipping = True
                continue
        if line.startswith("SPC") and not line.startswith("SPC1"):
            fields = line.split()
            if len(fields) >= 3 and int(fields[2]) in replacements:
                continue
        result.append(line)
    return result


def create_deck(output: Path, *, overwrite: bool = False) -> Path:
    """Generate the RBE3 bearing variant and return its output path."""
    if output.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing deck {output}.")
    deck = read_structural_bdf(SOURCE, default_material=MATERIAL)
    if deck.connections is None:
        raise ValueError("The source deck contains no connection definitions.")
    outer_nodes = {
        reference: _outer_ring_nodes(deck, reference)
        for _, reference, _, _ in BEARINGS
    }
    positions = {int(row[0]): row[1:4] for row in deck.nodes}

    cards = ["$", "$$ RBE3 bearing replacement generated from Nelson_rbe2.bdf"]
    for eid, reference, virtual, _ in BEARINGS:
        x, y, z = positions[reference]
        cards.append(f"GRID,{virtual},,{x:.12g},{y:.12g},{z:.12g}")
        cards.extend(_rbe3_lines(eid, reference, outer_nodes[reference]))
    cards.extend((
        "$ Fully constrain the virtual bearing-ground nodes.",
        # Keep SID 1: the source case-control section activates ``SPC = 1``.
        "SPC1,1,123456,300001,400001",
        "$ CELAS2: 4.378E+7 in XYZ at bearing 1, and in XY at bearing 2.",
    ))
    eid = 23010
    for _, reference, virtual, dofs in BEARINGS:
        for dof in dofs:
            cards.append(
                f"CELAS2,{eid},{BEARING_STIFFNESS:.6E},{reference},{dof},"
                f"{virtual},{dof}"
            )
            eid += 1
    cards.append("$ Optional transverse CDAMP2 terms: 2627.0 in XY at both bearings.")
    for _, reference, virtual, _ in BEARINGS:
        for dof in (1, 2):
            cards.append(
                f"CDAMP2,{eid},{BEARING_DAMPING:.6f},{reference},{dof},"
                f"{virtual},{dof}"
            )
            eid += 1

    source_lines = _without_original_bearing_constraints(SOURCE)
    try:
        end = next(index for index, line in enumerate(source_lines)
                   if line.strip().upper().startswith("ENDDATA"))
    except StopIteration as exc:
        raise ValueError("Source deck has no ENDDATA card.") from exc
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "\n".join((*source_lines[:end], *cards, *source_lines[end:])) + "\n",
        encoding="utf-8",
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true",
                        help="replace an existing output deck")
    args = parser.parse_args()
    path = create_deck(args.output, overwrite=args.force)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
