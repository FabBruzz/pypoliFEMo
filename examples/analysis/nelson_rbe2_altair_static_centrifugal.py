"""Plot the centrifugal preload state of the Altair-matched Nelson RBE2 model."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np

from pypolifemo import (
    AnalysisModel,
    StaticSpec,
    export_result,
    run_analysis,
    von_mises,
)
from pypolifemo.io import read_structural_bdf
from pypolifemo.visualization import to_pyvista


RPM = 20_000.0
E_STEEL = 208_000.0
NU_STEEL = 0.30
RHO_STEEL = 7.806e-9


def _save_field(
    assembly, displacement, values, name: str, label: str, path: Path, *, cmap="jet"
) -> None:
    import pyvista as pv

    magnitude = np.linalg.norm(
        np.asarray(displacement).reshape(-1, assembly.dofs_per_node)[:, :3], axis=1
    )
    scale = 0.08 * np.ptp(assembly.nodes[:, 3]) / max(magnitude.max(), 1.0e-20)
    grid = to_pyvista(
        assembly,
        displacement=displacement,
        scale=scale,
        point_data={name: values},
    ).extract_surface()
    plotter = pv.Plotter(off_screen=True, window_size=(1600, 1000))
    plotter.add_mesh(grid, scalars=name, cmap=cmap, show_edges=False)
    plotter.add_axes()
    plotter.add_text(label)
    plotter.view_isometric()
    plotter.screenshot(path)
    plotter.export_html(path.with_suffix(".html"))
    plotter.close()


def main() -> None:
    here = Path(__file__).resolve().parent
    output = here / "results" / (
        "Nelson_rbe2_altair_static_fcen_20000rpm_axial_datum_"
        + datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    output.mkdir(parents=True, exist_ok=True)
    deck = read_structural_bdf(
        here.parent / "nastran" / "Nelson_rbe2_altair.bdf",
        default_material=(E_STEEL, NU_STEEL, RHO_STEEL),
    )
    omega = RPM * 2.0 * np.pi / 60.0
    model = AnalysisModel.from_deck(deck)
    static = run_analysis(
        model,
        StaticSpec("centrifugal_preload_20000rpm", spin_speed=omega, centrifugal=True),
    )
    recovery = static.recovery()
    displacement = static.displacement.reshape(-1, static.assembly.dofs_per_node)[:, :3]
    displacement_magnitude = np.linalg.norm(displacement, axis=1)
    radius = np.linalg.norm(static.assembly.nodes[:, 1:3], axis=1)
    radial_displacement = np.divide(
        np.sum(displacement[:, :2] * static.assembly.nodes[:, 1:3], axis=1),
        radius,
        out=np.zeros_like(radius),
        where=radius > 1.0e-12,
    )
    axial_displacement = displacement[:, 2]
    force_xyz = static.loads.reshape(-1, static.assembly.dofs_per_node)[:, :3]
    # Virtual bearing-ground nodes are not attached to solids and therefore
    # carry NaN recovered stress.  They are not part of any plotted surface.
    vm = np.nan_to_num(von_mises(recovery.nodal_stresses), nan=0.0)

    export_result(static, output)
    _save_field(
        static.assembly, static.displacement, displacement_magnitude,
        "displacement_magnitude", "Centrifugal displacement magnitude at 20,000 rpm [mm]",
        output / "centrifugal_displacement_magnitude.png",
    )
    _save_field(
        static.assembly, static.displacement, vm,
        "von_mises", "Centrifugal von Mises stress at 20,000 rpm [N/mm^2]",
        output / "centrifugal_von_mises.png",
    )
    _save_field(
        static.assembly, static.displacement, radial_displacement,
        "radial_displacement", "Radial displacement u_r at 20,000 rpm [mm]",
        output / "centrifugal_radial_displacement.png", cmap="coolwarm",
    )
    _save_field(
        static.assembly, static.displacement, axial_displacement,
        "axial_displacement", "Axial displacement u_z at 20,000 rpm [mm]",
        output / "centrifugal_axial_displacement.png", cmap="coolwarm",
    )
    np.savetxt(
        output / "centrifugal_preload_summary.csv",
        np.array([[RPM, omega, displacement_magnitude.max(), vm.max(), np.linalg.norm(static.loads), static.residual_norm,
                   radial_displacement.min(), radial_displacement.max(), axial_displacement.min(), axial_displacement.max(),
                   np.max(np.abs(force_xyz[:, 2]))]]),
        delimiter=",",
        header="rpm,omega_rad_s,max_displacement_mm,max_von_mises_n_per_mm2,force_norm_n,residual_norm,min_ur_mm,max_ur_mm,min_uz_mm,max_uz_mm,max_fcen_z_n",
        comments="",
    )
    print(f"Wrote centrifugal-preload results to {output}")
    print(f"max |u| = {displacement_magnitude.max():.8e} mm")
    print(f"max von Mises = {vm.max():.8e} N/mm^2")
    print(f"force norm = {np.linalg.norm(static.loads):.8e} N")
    print(f"free-DOF residual = {static.residual_norm:.8e}")
    print(f"u_r range = [{radial_displacement.min():.8e}, {radial_displacement.max():.8e}] mm")
    print(f"u_z range = [{axial_displacement.min():.8e}, {axial_displacement.max():.8e}] mm")
    print(f"max |Fcen,z| = {np.max(np.abs(force_xyz[:, 2])):.8e} N")


if __name__ == "__main__":
    main()
