"""Updated-geometry thin-ring Campbell analysis matching the APDL CSV deck.

Run from ``pythonport``::

    python examples/ansys/Thinring_NL_Campbell.py

For every 0--6000 RPM speed point this performs the same essential sequence
as ``Thinring_NL_Campbell_CSV.inp``: centrifugal static preload on weakly
grounded ring nodes, stress recovery/Ksigma, coordinate update, rebuilt
rotating matrices, then a Coriolis modal solve.  Output uses Python's
``exp(lambda*t)`` convention: exported ``stability_hz`` is
``real(lambda)/(2*pi)`` and ``damped_freq_hz`` is
``abs(imag(lambda))/(2*pi)``.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from pypolifemo import (
    AnalysisModel,
    DeformedCampbellSpec,
    ModelConnections,
    Spring,
    export_result,
    run_analysis,
    von_mises,
)
from pypolifemo.io import read_ansys_deck
from pypolifemo.visualization import to_pyvista


RPM_MAX = 6000.0
RPM_STEP = 200.0
MODE_COUNT = 40
WEAK_STIFFNESS = 1.0e-6
INTERMEDIATE_RPM = 3000.0


def _solid_ring_deck(path: Path):
    """Import only SOLID185 ring mesh; discard legacy COMBIN14 CDB hardware."""
    deck = read_ansys_deck(path)
    solid_nodes = np.unique(deck.elements[:, 1:].ravel())
    nodes = deck.nodes[np.isin(deck.nodes[:, 0].astype(int), solid_nodes)].copy()
    # APDL selects HM_3d solids then NSLE; this CDB's imported solids are that
    # component.  Existing COMBIN14 elements are deliberately skipped by the
    # reader because the APDL reference removes them before adding supports.
    return replace(deck, nodes=nodes, connections=None, element_types=None)


def _weak_foundation(node_ids: np.ndarray) -> ModelConnections:
    """Three grounded COMBIN14-equivalent springs at every ring node."""
    springs = tuple(
        Spring(int(node_id), dof, None, None, WEAK_STIFFNESS)
        for node_id in node_ids
        for dof in (1, 2, 3)
    )
    return ModelConnections(springs=springs)


def _visual_scale(assembly, displacement: np.ndarray, fraction: float = 0.06) -> float:
    """Scale a displacement so its maximum is a visible mesh fraction."""
    translation = np.asarray(displacement).reshape(-1, assembly.dofs_per_node)[:, :3]
    maximum = np.linalg.norm(translation, axis=1).max()
    extent = np.ptp(assembly.nodes[:, 1:4], axis=0).max()
    return fraction * extent / max(maximum, np.finfo(float).tiny)


def _save_field(
    assembly,
    displacement: np.ndarray,
    values: np.ndarray,
    name: str,
    title: str,
    path: Path,
) -> None:
    """Write an isometric jet-coloured surface image."""
    import pyvista as pv

    grid = to_pyvista(
        assembly,
        displacement=displacement,
        scale=_visual_scale(assembly, displacement),
        point_data={name: values},
    ).extract_surface(algorithm="dataset_surface")
    plotter = pv.Plotter(off_screen=True, window_size=(1600, 1000))
    plotter.add_mesh(grid, scalars=name, cmap="jet", show_edges=False)
    plotter.add_axes()
    plotter.add_text(title, font_size=12)
    plotter.view_isometric()
    plotter.screenshot(path)
    plotter.close()


def _phase_aligned_real_mode(mode: np.ndarray, dofs_per_node: int) -> np.ndarray:
    """Use one reproducible real phase of a complex Campbell eigenvector."""
    mode = np.asarray(mode, dtype=complex).reshape(-1).copy()
    translation = mode.reshape(-1, dofs_per_node)[:, :3]
    pivot = int(np.argmax(np.linalg.norm(translation, axis=1)))
    pivot_value = translation[pivot, np.argmax(np.abs(translation[pivot]))]
    mode *= np.exp(-1j * np.angle(pivot_value))
    return np.real(mode)


def _save_zero_speed_modes(model, result, output: Path) -> None:
    """Render all requested nominal-zero-speed modes as jet isometric images."""
    directory = output / "zero_speed_modes"
    directory.mkdir(parents=True, exist_ok=True)
    speed = float(result.speeds[0])
    reference = model.assemble(gyro=True, rotating_body=True, spin_speed=speed)
    nodes = np.asarray(model.nodes, dtype=float).copy()
    nodes[:, 1:4] += result.static_displacements[0].reshape(
        -1, reference.dofs_per_node
    )[:, :3]
    assembly = replace(model, nodes=nodes).assemble(
        gyro=True, rotating_body=True, spin_speed=speed
    )
    for index in range(result.modes[0].shape[1]):
        mode = _phase_aligned_real_mode(result.modes[0][:, index], assembly.dofs_per_node)
        magnitude = np.linalg.norm(
            mode.reshape(-1, assembly.dofs_per_node)[:, :3], axis=1
        )
        _save_field(
            assembly, mode, magnitude, "displacement_magnitude",
            f"Nominal-zero-speed mode {index + 1}: {result.frequencies[0, index]:.3f} Hz",
            directory / f"mode_{index + 1:03d}.png",
        )


def _save_intermediate_static_check(model, result, output: Path) -> None:
    """Render intermediate-speed centrifugal deformation and recovered stress."""
    index = int(np.argmin(np.abs(result.speeds * 60.0 / (2.0 * np.pi) - INTERMEDIATE_RPM)))
    speed = float(result.speeds[index])
    rpm = speed * 60.0 / (2.0 * np.pi)
    reference = model.assemble(gyro=True, rotating_body=True, spin_speed=speed)
    displacement = result.static_displacements[index]
    translation = displacement.reshape(-1, reference.dofs_per_node)[:, :3]
    magnitude = np.linalg.norm(translation, axis=1)
    recovery = reference.recover_strains_stresses(displacement)
    stress = np.nan_to_num(von_mises(recovery.nodal_stresses), nan=0.0)
    directory = output / "intermediate_static_check"
    directory.mkdir(parents=True, exist_ok=True)
    _save_field(
        reference, displacement, magnitude, "displacement_magnitude",
        f"Centrifugal displacement magnitude at {rpm:.0f} rpm [mm]",
        directory / "deformed_displacement_magnitude.png",
    )
    _save_field(
        reference, displacement, stress, "von_mises",
        f"Centrifugal von Mises stress at {rpm:.0f} rpm [N/mm^2]",
        directory / "deformed_von_mises.png",
    )


def main() -> None:
    here = Path(__file__).resolve().parent
    deck = _solid_ring_deck(here / "Thinring.cdb")
    model = replace(
        AnalysisModel.from_deck(deck),
        connections=_weak_foundation(deck.nodes[:, 0].astype(int)),
        element_types=None,
    )
    requested_rpm = np.arange(0.0, RPM_MAX + RPM_STEP, RPM_STEP)
    speeds_rad_s = requested_rpm * 2.0 * np.pi / 60.0
    # Preserve the APDL deck's explicit 0.1 rad/s replacement at its first
    # point, including its resulting 0.95493 RPM value in the CSV.
    speeds_rad_s[0] = 0.1
    speeds_rpm = speeds_rad_s * 60.0 / (2.0 * np.pi)
    result = run_analysis(
        model,
        DeformedCampbellSpec(
            "Thinring_pypolifemo_NL_Campbell",
            speeds_rad_s,
            MODE_COUNT,
            normalization="mass",
            include_coriolis=True,
        ),
    )
    output = here / "results" / "Thinring_pypolifemo"
    export_result(result, output)

    rows = np.column_stack((
        np.repeat(speeds_rpm, MODE_COUNT),
        np.repeat(speeds_rad_s, MODE_COUNT),
        np.tile(np.arange(1, MODE_COUNT + 1), speeds_rad_s.size),
        result.frequencies.ravel(),
        result.growth_rate.ravel() / (2.0 * np.pi),
        np.abs(result.eigenvalues).ravel() / (2.0 * np.pi),
    ))
    csv_path = output / "Thinring_pypolifemo_NL_Campbell_frequencies.csv"
    np.savetxt(
        csv_path, rows, delimiter=",",
        header=("spin_rpm,spin_rad_s,mode,damped_freq_hz,"
                "stability_hz,freq_abs_hz"),
        comments="",
    )
    np.savez_compressed(
        output / "Thinring_pypolifemo_NL_Campbell_matrices.npz",
        speeds_rad_s=result.speeds,
        static_displacements=result.static_displacements,
        ksigma_diagonal=np.asarray([value.diagonal() for value in result.stress_stiffness]),
        kspin_diagonal=np.asarray([value.diagonal() for value in result.spin_stiffness]),
    )
    _save_zero_speed_modes(model, result, output)
    _save_intermediate_static_check(model, result, output)
    print(f"Wrote {csv_path} and updated-geometry state/matrix summaries to {output}")


if __name__ == "__main__":
    main()
