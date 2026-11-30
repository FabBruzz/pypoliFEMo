"""Compute and plot the complete 20-mode Nelson RBE2 Campbell sweep.

Run from ``pythonport``::

    $env:PYVISTA_OFF_SCREEN = "true"
    python examples/analysis/nelson_rbe2_full_campbell.py

The BDF currently contains RBE2, not RBE3, cards.  The connection plot
therefore highlights its RBE2 reference nodes and says so in the title.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import linalg
from scipy.sparse import linalg as spla

from pypolifemo import AnalysisModel, CampbellSpec, export_result, run_analysis
from pypolifemo.io import read_structural_bdf
from pypolifemo.visualization import to_pyvista


E_STEEL = 210_000.0
NU_STEEL = 0.30
RHO_STEEL = 7.85e-9
MODE_COUNT = 20
MODAL_BASIS_SIZE = 100


def _rpm_to_rad_s(rpm: np.ndarray) -> np.ndarray:
    return np.asarray(rpm, dtype=float) * 2.0 * np.pi / 60.0


def _save_mode_shape(assembly, mode: np.ndarray, path: Path, title: str) -> None:
    """Save a deformed real-part mode shape coloured by displacement magnitude."""
    import pyvista as pv

    # Campbell modes may be slices of a disk-backed, read-only ``.npy``
    # store.  Phase normalization below is in-place, so detach the working
    # vector before modifying it; otherwise figure export aborts after the
    # expensive eigensolve has completed.
    mode = np.asarray(mode, dtype=complex).reshape(-1).copy()
    pivot = int(np.argmax(np.abs(mode)))
    mode *= np.exp(-1j * np.angle(mode[pivot]))
    mode /= max(np.max(np.abs(mode)), np.finfo(float).tiny)
    vector = np.real(mode).reshape(-1, assembly.dofs_per_node)[:, :3]
    magnitude = np.linalg.norm(vector, axis=1)
    extent = np.ptp(assembly.nodes[:, 1:4], axis=0).max()
    scale = 0.06 * extent / max(magnitude.max(), np.finfo(float).tiny)
    grid = to_pyvista(
        assembly,
        displacement=mode,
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


def _save_connection_mesh(assembly, deck, path: Path) -> None:
    """Save the undeformed mesh, marking RBE3 nodes or actual RBE2 references."""
    import pyvista as pv

    grid = to_pyvista(assembly).extract_surface()
    connections = deck.connections
    rbe3 = () if connections is None else connections.rbe3
    rbe2 = () if connections is None else connections.rbe2
    node_rows = {int(node_id): index for index, node_id in enumerate(assembly.nodes[:, 0])}
    def points(ids):
        return np.asarray([assembly.nodes[node_rows[node], 1:4] for node in ids])

    plotter = pv.Plotter(off_screen=True, window_size=(1800, 1200))
    plotter.add_mesh(grid, color="lightgrey", show_edges=True, opacity=0.55)
    if rbe3:
        plotter.add_points(points([item.reference_node for item in rbe3]), color="crimson",
                           point_size=18, render_points_as_spheres=True,
                           label="RBE3 reference nodes")
    if rbe2:
        plotter.add_points(points([item.master_node for item in rbe2]), color="darkorange",
                           point_size=18, render_points_as_spheres=True,
                           label="RBE2 master nodes")
        slave_ids = sorted({node for item in rbe2 for node in item.dependent_nodes})
        plotter.add_points(points(slave_ids), color="deepskyblue", point_size=7,
                           render_points_as_spheres=True, label="RBE2 slave nodes")
    if rbe3 or rbe2:
        plotter.add_legend()
    plotter.add_axes()
    plotter.add_text("Nelson rotor FEM mesh and connection reference nodes", font_size=12)
    plotter.view_isometric()
    plotter.screenshot(path)
    plotter.close()


def _modal_reduced_campbell(model, speeds: np.ndarray):
    """Solve the damped sweep in a retained undamped modal subspace.

    A direct 145k-state shift-invert solve needs a new SuperLU factorization
    per speed and exhausts memory on this computer.  The retained subspace is
    deliberately larger than the 20 reported branches so gyroscopic coupling
    to nearby modes is represented.  Results must be regarded as converged
    only after repeating with a larger ``MODAL_BASIS_SIZE``.
    """
    assembly = model.assemble(gyro=True)
    transform = assembly.T
    K = (transform.T @ assembly.K @ transform).tocsr()
    M = (transform.T @ assembly.M @ transform).tocsr()
    C_unit = (transform.T @ (assembly.C + assembly.G) @ transform).tocsr()
    values, basis = spla.eigsh(
        K, k=MODAL_BASIS_SIZE, M=M, sigma=0.0, which="LM"
    )
    order = np.argsort(values)
    values, basis = values[order], basis[:, order]
    C_modal = basis.T @ (C_unit @ basis)
    K_modal = np.diag(values)
    identity = np.eye(MODAL_BASIS_SIZE)
    zeros = np.zeros_like(identity)
    branches = np.empty((speeds.size, MODE_COUNT), dtype=complex)
    frequencies = np.empty((speeds.size, MODE_COUNT), dtype=float)
    endpoint_q: dict[int, np.ndarray] = {}
    previous = None

    for index, speed in enumerate(speeds):
        state = np.block(
            [[zeros, identity], [-K_modal, -speed * C_modal]]
        )
        eigs, vectors = linalg.eig(state, check_finite=False)
        positive = np.flatnonzero(np.imag(eigs) >= 0.0)
        positive = positive[np.argsort(np.abs(np.imag(eigs[positive])))[:MODE_COUNT]]
        eigs, q = eigs[positive], vectors[:MODAL_BASIS_SIZE, positive]
        if previous is not None:
            mac = np.abs(previous.conj().T @ q) ** 2
            mac /= np.maximum(
                np.sum(np.abs(previous) ** 2, axis=0)[:, None]
                * np.sum(np.abs(q) ** 2, axis=0)[None, :],
                np.finfo(float).tiny,
            )
            chosen = []
            for row in mac:
                for column in np.argsort(row)[::-1]:
                    if int(column) not in chosen:
                        chosen.append(int(column))
                        break
            chosen = np.asarray(chosen)
            eigs, q = eigs[chosen], q[:, chosen]
        previous = q
        branches[index] = eigs
        frequencies[index] = np.abs(np.imag(eigs)) / (2.0 * np.pi)
        if index in (0, speeds.size - 1):
            endpoint_q[index] = q

    full_basis = np.asarray(transform @ basis)
    endpoint_modes = {
        index: full_basis @ q for index, q in endpoint_q.items()
    }
    return assembly, branches, frequencies, endpoint_modes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--method", choices=("modal-reduced", "exact-eigs"), default="modal-reduced",
        help="exact-eigs uses scipy.sparse.linalg.eigs and may exhaust SuperLU memory.",
    )
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = here / "results" / f"Nelson_rbe2_campbell_{args.method}_{stamp}"
    figures = output / "figures"
    figures.mkdir(parents=True)

    deck = read_structural_bdf(
        here.parent / "nastran" / "Nelson_rbe2.bdf",
        default_material=(E_STEEL, NU_STEEL, RHO_STEEL),
    )
    model = AnalysisModel.from_deck(deck)
    speeds_rpm = np.arange(0.0, 100_000.0 + 1.0, 5_000.0)
    speeds = _rpm_to_rad_s(speeds_rpm)
    if args.method == "exact-eigs":
        campbell = run_analysis(
            model,
            CampbellSpec(
                "campbell", speeds, MODE_COUNT, "stationary", False,
                normalization="max", synchronous_orders=(1.0, 2.0),
                include_coriolis=False,
                mode_storage_path=output / "campbell_full_modes.npy",
            ),
        )
        export_result(campbell, output)
        assembly = campbell.assembly
        eigenvalues = campbell.eigenvalues
        frequencies = campbell.frequencies
        endpoint_modes = {0: campbell.modes[0], speeds.size - 1: campbell.modes[-1]}
        result_label = "exact scipy.sparse.linalg.eigs (G only)"
    else:
        assembly, eigenvalues, frequencies, endpoint_modes = _modal_reduced_campbell(
            model, speeds
        )
        np.savez_compressed(
            output / "campbell_modal_reduced.npz",
            speeds_rad_s=speeds,
            speeds_rpm=speeds_rpm,
            eigenvalues=eigenvalues,
            frequencies_hz=frequencies,
            modal_basis_size=MODAL_BASIS_SIZE,
        )
        result_label = "100-mode reduction"
    np.savetxt(
        output / "campbell_rpm.csv",
        np.column_stack((speeds_rpm, frequencies)),
        delimiter=",",
        header="rpm," + ",".join(f"mode_{i:02d}_hz" for i in range(1, MODE_COUNT + 1)),
        comments="",
    )

    figure, axis = plt.subplots(figsize=(12, 8))
    for mode in range(MODE_COUNT):
        axis.plot(speeds, frequencies[:, mode])
    for synchronous_order in (1.0, 2.0):
        axis.plot(speeds, speeds * synchronous_order / (2.0 * np.pi), "--", linewidth=1,
                  label=f"{synchronous_order:g}x synchronous")
    axis.set_xlabel("Spin speed [rad/s]")
    axis.set_ylabel("Frequency [Hz]")
    axis.legend()
    axis.set_title(f"Nelson rotor Campbell diagram: first 20 modes ({result_label})")
    figure.savefig(figures / "campbell_diagram.png", dpi=200, bbox_inches="tight")
    plt.close(figure)

    _save_connection_mesh(assembly, deck, figures / "fem_mesh_connections.png")
    for speed_index, speed_rpm, velocity in (
        (0, speeds_rpm[0], "000000"),
        (speeds.size - 1, speeds_rpm[-1], "100000"),
    ):
        for mode_index in range(MODE_COUNT):
            frequency = frequencies[speed_index, mode_index]
            _save_mode_shape(
                assembly,
                endpoint_modes[speed_index][:, mode_index],
                figures / f"mode_{mode_index + 1:02d}_{velocity}rpm.png",
                f"Mode {mode_index + 1} at {speed_rpm:,.0f} rpm ({frequency:.3f} Hz)",
            )
    print(f"Wrote {result_label} Campbell result and 42 figures to {output}")


if __name__ == "__main__":
    main()
