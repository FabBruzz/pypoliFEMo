"""Run and visualize the first 20 zero-rpm modes of the RBE3 Nelson rotor.

Run from ``pythonport``::

    $env:PYVISTA_OFF_SCREEN = "true"
    python examples/analysis/nelson_rbe3_modal.py
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np

from pypolifemo import AnalysisModel, ModalSpec, export_result, run_analysis
from pypolifemo.io import read_structural_bdf
from pypolifemo.visualization import to_pyvista


E_STEEL = 208_000.0
NU_STEEL = 0.30
RHO_STEEL = 7.806e-9
MODE_COUNT = 20


def _node_points(assembly, node_ids: list[int]) -> np.ndarray:
    """Return coordinates in assembly order for the supplied GRID IDs."""
    rows = {int(node_id): row for row, node_id in enumerate(assembly.nodes[:, 0])}
    return np.asarray([assembly.nodes[rows[node], 1:4] for node in node_ids])


def _save_connection_mesh(assembly, deck, path: Path, connection_name: str) -> None:
    """Save the surface mesh and its outer-ring RBE connection nodes."""
    import pyvista as pv

    connections = deck.connections
    if connections is None:
        raise ValueError("The modal deck must contain bearing connections.")
    grid = to_pyvista(assembly).extract_surface()
    if connections.rbe3:
        references = [item.reference_node for item in connections.rbe3]
        outer_nodes = sorted({node for item in connections.rbe3
                              for node in item.independent_nodes})
    elif connections.rbe2:
        references = [item.master_node for item in connections.rbe2]
        outer_nodes = sorted({node for item in connections.rbe2
                              for node in item.dependent_nodes})
    else:
        raise ValueError("The modal deck must contain RBE2 or RBE3 connections.")
    grounds = [300001, 400001]

    plotter = pv.Plotter(off_screen=True, window_size=(1800, 1200))
    plotter.add_mesh(grid, color="lightgrey", show_edges=True, opacity=0.55)
    plotter.add_points(_node_points(assembly, outer_nodes), color="deepskyblue",
                       point_size=7, render_points_as_spheres=True,
                       label=f"{connection_name} outer-ring nodes")
    plotter.add_points(_node_points(assembly, references), color="crimson",
                       point_size=20, render_points_as_spheres=True,
                       label=f"{connection_name} reference nodes")
    plotter.add_points(_node_points(assembly, grounds), color="black",
                       point_size=15, render_points_as_spheres=True,
                       label="SPC-grounded virtual nodes")
    plotter.add_legend()
    plotter.add_axes()
    plotter.add_text(f"Nelson rotor FEM mesh with {connection_name} bearing connections",
                     font_size=12)
    plotter.view_isometric()
    plotter.screenshot(path)
    plotter.close()


def _save_mode_shape(assembly, mode: np.ndarray, path: Path, title: str) -> None:
    """Save a phase-aligned, deformed real-part modal displacement image."""
    import pyvista as pv

    vector = np.asarray(mode, dtype=complex).reshape(-1).copy()
    pivot = int(np.argmax(np.abs(vector)))
    vector *= np.exp(-1j * np.angle(vector[pivot]))
    vector /= max(np.max(np.abs(vector)), np.finfo(float).tiny)
    displacement = np.real(vector).reshape(-1, assembly.dofs_per_node)[:, :3]
    magnitude = np.linalg.norm(displacement, axis=1)
    extent = np.ptp(assembly.nodes[:, 1:4], axis=0).max()
    scale = 0.06 * extent / max(magnitude.max(), np.finfo(float).tiny)
    grid = to_pyvista(
        assembly,
        displacement=vector,
        scale=scale,
        point_data={"displacement_magnitude": magnitude},
    )
    plotter = pv.Plotter(off_screen=True, window_size=(1800, 1200))
    plotter.add_mesh(grid, scalars="displacement_magnitude", cmap="jet")
    plotter.add_axes()
    plotter.add_text(title, font_size=12)
    plotter.view_isometric()
    plotter.screenshot(path)
    plotter.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deck", type=Path,
                        default=Path(__file__).resolve().parents[1] / "nastran" / "Nelson_rbe3.bdf")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    deck_path = args.deck.resolve()
    output = here / "results" / f"{deck_path.stem}_modal_0rpm_{stamp}"
    figures = output / "figures"
    figures.mkdir(parents=True)
    deck = read_structural_bdf(
        deck_path,
        default_material=(E_STEEL, NU_STEEL, RHO_STEEL),
    )
    modal = run_analysis(
        AnalysisModel.from_deck(deck),
        ModalSpec("modal_0rpm", MODE_COUNT, normalization="max"),
    )
    export_result(modal, output)
    np.savetxt(
        output / "modal_frequencies_hz.csv",
        np.column_stack((np.arange(1, MODE_COUNT + 1), modal.frequencies)),
        delimiter=",",
        header="mode,frequency_hz",
        comments="",
    )
    connection_name = "RBE3" if deck.connections.rbe3 else "RBE2"
    _save_connection_mesh(
        modal.assembly, deck, figures / f"fem_mesh_{connection_name.lower()}.png",
        connection_name,
    )
    for index, frequency in enumerate(modal.frequencies, start=1):
        _save_mode_shape(
            modal.assembly,
            modal.modes[:, index - 1],
            figures / f"mode_{index:02d}.png",
            f"RBE3 Nelson rotor: mode {index} at 0 rpm ({frequency:.6f} Hz)",
        )
    print(f"Wrote 20 zero-rpm modes and 21 figures to {output}")
    print("Modal frequencies [Hz]:")
    for index, frequency in enumerate(modal.frequencies, start=1):
        print(f"{index:2d}: {frequency:.9f}")


if __name__ == "__main__":
    main()
