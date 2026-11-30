"""Create an Altair-unit-matched outer-ring RBE2 Nelson comparison deck.

The current mesh and the two virtual SPC-grounded support nodes are retained.
The bearing definition is converted from the Altair reference's N-m-kg values
to this project's N-mm-tonne convention: two transverse springs of 4.378E4
N/mm and two transverse dampers of 2.627 N-s/mm, at each bearing.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from pypolifemo.io import read_structural_bdf

from create_nelson_rbe2_outer_deck import _rbe2_lines


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "Nelson_rbe3.bdf"
DEFAULT_OUTPUT = HERE / "Nelson_rbe2_altair.bdf"
MATERIAL = (208_000.0, 0.30, 7.806e-9)
BEARING_STIFFNESS = 4.378e4  # N/mm = 4.378e7 N/m
BEARING_DAMPING = 2.627  # N-s/mm = 2627 N-s/m


def _without_rbe3_bearings(source: Path) -> list[str]:
    """Remove RBE3 cards and the superseded CELAS2/CDAMP2 support cards."""
    result: list[str] = []
    skipping_rbe3 = False
    for line in source.read_text(encoding="utf-8").splitlines():
        if skipping_rbe3:
            if line.startswith("+,"):
                continue
            skipping_rbe3 = False
        if line.startswith("RBE3,"):
            skipping_rbe3 = True
            continue
        if line.startswith("CELAS2,230") or line.startswith("CDAMP2,230"):
            continue
        result.append(line)
    return result


def create_deck(output: Path, *, overwrite: bool = False) -> Path:
    """Create and return the unit-consistent RBE2 comparison deck."""
    if output.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing deck {output}.")
    deck = read_structural_bdf(SOURCE, default_material=MATERIAL)
    if deck.connections is None or len(deck.connections.rbe3) != 2:
        raise ValueError("Source deck must contain exactly two RBE3 cards.")
    cards = [
        "$",
        "$$ Altair-matched RBE2 comparison: XY K=4.378E4 N/mm, C=2.627 N-s/mm.",
    ]
    for offset, rbe3 in enumerate(deck.connections.rbe3):
        cards.extend(_rbe2_lines(
            23200 + offset,
            int(rbe3.reference_node),
            tuple(int(node) for node in rbe3.independent_nodes),
        ))
    eid = 23210
    for reference, ground in ((100001, 300001), (200001, 400001)):
        for dof in (1, 2):
            cards.append(
                f"CELAS2,{eid},{BEARING_STIFFNESS:.6E},{reference},{dof},"
                f"{ground},{dof}"
            )
            eid += 1
    # A real rotor needs one axial datum.  The transverse bearings deliberately
    # remain XY-only, but this SPC removes the otherwise free rigid Z mode
    # without introducing an artificial axial bearing stiffness.
    cards.append("$ Axial datum: remove rigid-body Z translation at bearing 1.")
    cards.append("SPC1,1,3,100001")
    for reference, ground in ((100001, 300001), (200001, 400001)):
        for dof in (1, 2):
            cards.append(
                f"CDAMP2,{eid},{BEARING_DAMPING:.6f},{reference},{dof},"
                f"{ground},{dof}"
            )
            eid += 1
    source_lines = _without_rbe3_bearings(SOURCE)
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
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    print(f"Wrote {create_deck(args.output, overwrite=args.force)}")


if __name__ == "__main__":
    main()
