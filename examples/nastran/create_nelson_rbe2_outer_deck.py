"""Create the outer-ring RBE2 bearing variant of the Nelson rotor.

The source is the RBE3 bearing deck.  Virtual grounded nodes, CELAS2 bearing
stiffnesses, and transverse CDAMP2 terms are retained exactly; only the two
RBE3 interpolation cards are replaced with all-DOF RBE2 ties using the same
60 outer-radius nodes per bearing.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from pypolifemo.io import read_structural_bdf


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "Nelson_rbe3.bdf"
DEFAULT_OUTPUT = HERE / "Nelson_rbe2_outer.bdf"
MATERIAL = (208_000.0, 0.30, 7.806e-9)


def _without_rbe3(source: Path) -> list[str]:
    """Return source lines after removing both complete free-field RBE3 cards."""
    result: list[str] = []
    skipping = False
    for line in source.read_text(encoding="utf-8").splitlines():
        if skipping:
            if line.startswith("+,"):
                continue
            skipping = False
        if line.startswith("RBE3,"):
            skipping = True
            continue
        result.append(line)
    return result


def _rbe2_lines(eid: int, master: int, dependents: tuple[int, ...]) -> list[str]:
    """Write a free-field all-DOF RBE2, wrapped over continuation lines."""
    fields = ["RBE2", str(eid), str(master), "123456"]
    fields.extend(str(node) for node in dependents)
    lines = [",".join(fields[:9])]
    for start in range(9, len(fields), 8):
        lines.append("+," + ",".join(fields[start : start + 8]))
    return lines


def create_deck(output: Path, *, overwrite: bool = False) -> Path:
    """Create the RBE2 outer-ring deck and return the output path."""
    if output.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing deck {output}.")
    deck = read_structural_bdf(SOURCE, default_material=MATERIAL)
    if deck.connections is None or len(deck.connections.rbe3) != 2:
        raise ValueError("Source deck must contain exactly two RBE3 cards.")
    cards = [
        "$",
        "$$ Outer-radius RBE2 replacement generated from Nelson_rbe3.bdf",
        "$ The Python RBE2 is a same-DOF tie; restrain otherwise massless",
        "$ reference rotations without changing the translational bearings.",
        "SPC1,1,456,100001,200001",
    ]
    for offset, rbe3 in enumerate(deck.connections.rbe3):
        cards.extend(_rbe2_lines(
            23100 + offset,
            int(rbe3.reference_node),
            tuple(int(node) for node in rbe3.independent_nodes),
        ))
    source_lines = _without_rbe3(SOURCE)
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
